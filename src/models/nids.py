import os
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Input
import numpy as np

class BaseDetector:
    """Base class for NIDS detectors."""
    def __init__(self, input_dim=41):
        self.input_dim = input_dim
        self.model = None
        self.model_name = "Base"

    def train(self, X_train, y_train, epochs=5, batch_size=64, validation_split=0.1):
        print(f"[{self.model_name}] Training started...")
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        return history

    def predict(self, X):
        return (self.model.predict(X) > 0.5).astype("int32")
    
    def predict_proba(self, X):
        return self.model.predict(X)

    def evaluate(self, X_test, y_test):
        print(f"[{self.model_name}] Evaluating...")
        return self.model.evaluate(X_test, y_test, verbose=0)

    def save(self, filepath):
        self.model.save(filepath)
        print(f"[{self.model_name}] Saved to {filepath}")

    def load(self, filepath):
        if os.path.exists(filepath):
            self.model = load_model(filepath)
            print(f"[{self.model_name}] Loaded from {filepath}")
        else:
            print(f"[{self.model_name}] File not found at {filepath}")

class LinearDetector(BaseDetector):
    """
    Logistic Regression implemented as a single-layer Neural Network.
    Useful for educational comparison: Linear models are often less robust to non-linear attacks
    but easier to secure against basic perturbations if regularization is high.
    """
    def __init__(self, input_dim=41):
        super().__init__(input_dim)
        self.model_name = "LinearDetector (Logistic)"
        self.model = self._build_model()

    def _build_model(self):
        model = Sequential()
        model.add(Input(shape=(self.input_dim,)))
        # A single dense layer with sigmoid activation IS Logistic Regression
        model.add(Dense(1, activation='sigmoid'))
        
        model.compile(
            loss='binary_crossentropy',
            optimizer='adam',
            metrics=['accuracy']
        )
        return model

class DeepDetector(BaseDetector):
    """
    Multi-Layer Perceptron (MLP) for NIDS.
    Deep models catch complex patterns but can be fragile to adversarial examples.
    """
    def __init__(self, input_dim=41):
        super().__init__(input_dim)
        self.model_name = "DeepDetector (MLP)"
        self.model = self._build_model()

    def _build_model(self):
        model = Sequential()
        model.add(Input(shape=(self.input_dim,)))
        
        # Layer 1: High capacity + Stability
        model.add(Dense(128, activation='relu'))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(0.3))
        
        # Layer 2: Feature extraction
        model.add(Dense(64, activation='relu'))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(0.2))
        
        # Layer 3: Compression
        model.add(Dense(32, activation='relu'))
        
        # Output
        model.add(Dense(1, activation='sigmoid'))
        
        model.compile(
            loss='binary_crossentropy',
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        return model

# Backward compatibility alias
NetworkDefender = DeepDetector
