import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

class CaptchaSolver:
    def __init__(self, img_width=200, img_height=50, max_length=5, characters=None):
        self.img_width = img_width
        self.img_height = img_height
        self.max_length = max_length
        # Default vocabulary if none provided
        self.characters = characters if characters else "0123456789abcdefghijklmnopqrstuvwxyz"
        self.char_to_num = layers.StringLookup(
            vocabulary=list(self.characters), mask_token=None
        )
        self.num_to_char = layers.StringLookup(
            vocabulary=self.char_to_num.get_vocabulary(), mask_token=None, invert=True
        )
        self.model = self._build_model()

    def _build_model(self):
        # A standard CNN-RNN or simple CNN architecture for CTC
        input_img = layers.Input(
            shape=(self.img_width, self.img_height, 1), name="image", dtype="float32"
        )
        
        x = layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(input_img)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        
        # Reshape for RNN/Dense (width, height * filters)
        new_shape = ((self.img_width // 4), (self.img_height // 4) * 64)
        x = layers.Reshape(target_shape=new_shape)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.2)(x)
        
        # Output layer for CTC
        output = layers.Dense(len(self.char_to_num.get_vocabulary()) + 1, activation="softmax", name="dense_out")(x)
        
        model = models.Model(inputs=input_img, outputs=output, name="ocr_cnn")
        
        # CTC Loss would be computed externally or via a custom training loop in a full math impl
        # For simplicity in this toolkit structure, we define the structure.
        return model

    def solve(self, image_path):
        """
        Solves a single CAPTCHA image.
        Args:
            image_path (str): Path to image file.
        Returns:
            str: Predicted text.
        """
        if not os.path.exists(image_path):
            return "FILE_NOT_FOUND"
            
        # Placeholder logic for image loading and inference
        # In a real scenario, we'd load, resize, grayscale, normalize, and predict.
        # img = self.preprocess(image_path)
        # pred = self.model.predict(img)
        # decoded = self.decode(pred)
        return "CAPTCHA_PRED" # Mock return until weights are loaded

    def summary(self):
        self.model.summary()
