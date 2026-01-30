import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model
import glob

class CTCLayer(layers.Layer):
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss_fn = tf.keras.backend.ctc_batch_cost

    def call(self, y_true, y_pred):
        # Compute the training-time loss value and add it
        # to the layer using `self.add_loss()`.
        batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
        input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
        label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

        input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
        label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)

        # At test time, just return the computed predictions
        return y_pred

class CaptchaOCR:
    def __init__(self, img_width=200, img_height=50, max_length=5):
        self.img_width = img_width
        self.img_height = img_height
        self.max_length = max_length
        # Default vocabulary (alphanumeric)
        self.characters = sorted(list("2345678abcdefmnpwy")) # Common subset, can expand
        self.char_to_num = None
        self.num_to_char = None
        self.model = None
        self.prediction_model = None

    def build_vocab(self, all_labels):
        """Builds vocabulary from actual labels found."""
        unique_chars = set()
        for label in all_labels:
            for char in label:
                unique_chars.add(char)
        self.characters = sorted(list(unique_chars))
        
        self.char_to_num = layers.StringLookup(
            vocabulary=list(self.characters), mask_token=None
        )
        self.num_to_char = layers.StringLookup(
            vocabulary=self.char_to_num.get_vocabulary(), mask_token=None, invert=True
        )
        print(f"[OCR] Local Vocabulary built: {len(self.characters)} chars")

    def _build_model(self):
        # inputs
        input_img = layers.Input(
            shape=(self.img_width, self.img_height, 1), name="image", dtype="float32"
        )
        labels = layers.Input(name="label", shape=(None,), dtype="float32")

        # CNN
        x = layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(input_img)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
        x = layers.MaxPooling2D((2, 2))(x)

        # Reshape for RNN: (Batch, Width, Features)
        new_shape = ((self.img_width // 4), (self.img_height // 4) * 64)
        x = layers.Reshape(target_shape=new_shape, name="reshape")(x)
        x = layers.Dense(64, activation="relu", name="dense1")(x)
        x = layers.Dropout(0.2)(x)

        # RNN
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)

        # Output
        x = layers.Dense(len(self.characters) + 1, activation="softmax", name="dense2")(x)

        # CTC Loss Layer
        output = CTCLayer(name="ctc_loss")(labels, x)

        # Training Model
        model = Model(inputs=[input_img, labels], outputs=output)
        
        # Optimizer
        opt = tf.keras.optimizers.Adam()
        model.compile(optimizer=opt)
        
        # Inference Model (No CTC layer)
        self.prediction_model = Model(inputs=input_img, outputs=x)
        
        return model

    def encode_single_sample(self, img_path, label):
        # Read Image
        img = tf.io.read_file(img_path)
        img = tf.io.decode_png(img, channels=1)
        img = tf.image.convert_image_dtype(img, tf.float32)
        
        # Resize & Transpose
        # We transpose because the time dimension corresponds to the width
        img = tf.image.resize(img, [self.img_height, self.img_width])
        img = tf.transpose(img, perm=[1, 0, 2])
        
        # Label mapping
        label = self.char_to_num(tf.strings.unicode_split(label, input_encoding="UTF-8"))
        
        return {"image": img, "label": label}

    def create_dataset(self, img_paths, labels, batch_size=16):
        dataset = tf.data.Dataset.from_tensor_slices((img_paths, labels))
        dataset = (
            dataset.map(
                self.encode_single_sample, num_parallel_calls=tf.data.AUTOTUNE
            )
            .batch(batch_size)
            .prefetch(buffer_size=tf.data.AUTOTUNE)
        )
        return dataset

    def train(self, img_dir, epochs=50, batch_size=16):
        # Find images
        # Expecting format 'label.png' or similar logic, but for now assuming filename stem is label
        images = sorted(glob.glob(os.path.join(img_dir, "*.png")) + glob.glob(os.path.join(img_dir, "*.jpg")))
        if not images:
            print("[OCR] No images found for training.")
            return
            
        labels = [os.path.splitext(os.path.basename(x))[0] for x in images]
        
        # Build Vocabulary dynamically
        self.build_vocab(labels)
        
        # Split Data (manual split for simplicity 90/10)
        split_idx = int(0.9 * len(images))
        train_img, val_img = images[:split_idx], images[split_idx:]
        train_labels, val_labels = labels[:split_idx], labels[split_idx:]
        
        train_ds = self.create_dataset(train_img, train_labels, batch_size)
        val_ds = self.create_dataset(val_img, val_labels, batch_size)
        
        self.model = self._build_model()
        self.model.summary()
        
        print(f"[OCR] Starting training on {len(train_img)} images...")
        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs
        )
        return history

    def decode_batch_predictions(self, pred):
        input_len = np.ones(pred.shape[0]) * pred.shape[1]
        results = tf.keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0]
        
        output_text = []
        for res in results:
            res = tf.strings.reduce_join(self.num_to_char(res)).numpy().decode("utf-8")
            output_text.append(res)
        return output_text

    def predict(self, img_path):
        # Single image prediction
        img = tf.io.read_file(img_path)
        img = tf.io.decode_png(img, channels=1)
        img = tf.image.convert_image_dtype(img, tf.float32)
        img = tf.image.resize(img, [self.img_height, self.img_width])
        img = tf.transpose(img, perm=[1, 0, 2])
        img = tf.expand_dims(img, axis=0) # Batch dim
        
        preds = self.prediction_model.predict(img)
        pred_texts = self.decode_batch_predictions(preds)
        return pred_texts[0]
