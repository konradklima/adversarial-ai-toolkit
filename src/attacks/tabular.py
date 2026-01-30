import tensorflow as tf
import numpy as np

class TabularAttacker:
    def __init__(self, target_model):
        """
        Args:
            target_model (NetworkDefender): The trained NIDS model instance.
        """
        self.network_defender = target_model
        self.model = target_model.model  # Keras model
        self.loss_object = tf.keras.losses.BinaryCrossentropy()

    def generate(self, X, y, method='fgsm', eps=0.1, alpha=0.01, steps=10):
        """
        Generates adversarial examples.

        Args:
            X (np.array): Input features.
            y (np.array): True labels.
            method (str): 'fgsm' or 'pgd'.
            eps (float): Perturbation budget (epsilon).
            alpha (float): Step size for PGD.
            steps (int): Number of steps for PGD.

        Returns:
            np.array: Adversarial examples.
        """
        # Ensure inputs are tensors
        X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
        y_tensor = tf.convert_to_tensor(y, dtype=tf.float32)
        y_tensor = tf.reshape(y_tensor, (-1, 1))

        if method == 'fgsm':
            return self._fgsm_attack(X_tensor, y_tensor, eps).numpy()
        elif method == 'pgd':
            return self._pgd_attack(X_tensor, y_tensor, eps, alpha, steps).numpy()
        else:
            raise ValueError(f"Unknown method: {method}")

    def _get_gradient(self, X_tensor, y_tensor):
        with tf.GradientTape() as tape:
            tape.watch(X_tensor)
            prediction = self.model(X_tensor)
            loss = self.loss_object(y_tensor, prediction)
        
        gradient = tape.gradient(loss, X_tensor)
        return gradient

    def _fgsm_attack(self, X_tensor, y_tensor, eps):
        """Fast Gradient Sign Method"""
        gradient = self._get_gradient(X_tensor, y_tensor)
        signed_grad = tf.sign(gradient)
        X_adv = X_tensor + eps * signed_grad
        return X_adv

    def _pgd_attack(self, X_tensor, y_tensor, eps, alpha, steps):
        """Projected Gradient Descent (L-inf)"""
        X_adv = tf.identity(X_tensor)
        
        for _ in range(steps):
            gradient = self._get_gradient(X_adv, y_tensor)
            signed_grad = tf.sign(gradient)
            X_adv = X_adv + alpha * signed_grad
            
            # Projection (clip perturbation to epsilon ball)
            perturbation = tf.clip_by_value(X_adv - X_tensor, -eps, eps)
            X_adv = X_tensor + perturbation
            
            # Note: For tabular data normalized to N(0,1), we don't strictly clip to [0,1] 
            # unless we know the hard feature bounds. We'll skip hard feature range clipping here
            # or assume standard scaler outputs are unbound.
            
        return X_adv
