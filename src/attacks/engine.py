import tensorflow as tf
import numpy as np
import pandas as pd

class AdversarialEngine:
    def __init__(self, target_model):
        """
        Args:
            target_model (BaseDetector): The model to attack.
        """
        self.target_object = target_model
        self.model = target_model.model
        self.loss_object = tf.keras.losses.BinaryCrossentropy()

    def generate(self, X, y, method='fgsm', eps=0.1, alpha=0.01, steps=10):
        """Generates adversarial examples."""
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
        return tape.gradient(loss, X_tensor)

    def _fgsm_attack(self, X_tensor, y_tensor, eps):
        gradient = self._get_gradient(X_tensor, y_tensor)
        signed_grad = tf.sign(gradient)
        return X_tensor + eps * signed_grad

    def _pgd_attack(self, X_tensor, y_tensor, eps, alpha, steps):
        X_adv = tf.identity(X_tensor)
        for _ in range(steps):
            gradient = self._get_gradient(X_adv, y_tensor)
            signed_grad = tf.sign(gradient)
            X_adv = X_adv + alpha * signed_grad
            perturbation = tf.clip_by_value(X_adv - X_tensor, -eps, eps)
            X_adv = X_tensor + perturbation
        return X_adv

    def evaluate_transferability(self, X_adv, y_true, other_model):
        """
        Tests if adversarial examples generated for 'self.model' also fool 'other_model'.
        """
        print(f"\n[Attack] Testing Transferability: {self.target_object.model_name} -> {other_model.model_name}")
        
        # Predictions
        preds_origin = self.target_object.predict(X_adv)
        preds_transfer = other_model.predict(X_adv)
        
        # Attack Success Rate (assuming target is to FLIP the label)
        # For simplicity, if y_true is 1 (Attack), we want pred to be 0 (Normal).
        # Or generally, pred != y_true.
        
        success_origin = np.mean(preds_origin != y_true.reshape(-1, 1))
        success_transfer = np.mean(preds_transfer != y_true.reshape(-1, 1))
        
        print(f"   ASR on Source Model: {success_origin:.2%}")
        print(f"   ASR on Target Model: {success_transfer:.2%}")
        return success_origin, success_transfer

    def report_perturbation(self, X_original, X_adv, feature_names=None):
        """
        Educational: Shows which features were changed most to fool the model.
        """
        diff = X_adv - X_original
        mean_diff = np.mean(np.abs(diff), axis=0)
        
        print("\n[Educational] Feature Perturbation Analysis:")
        top_indices = np.argsort(mean_diff)[::-1][:5]
        
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(X_original.shape[1])]
            
        for i in top_indices:
            print(f"   {feature_names[i]}: avg change of {mean_diff[i]:.4f}")
