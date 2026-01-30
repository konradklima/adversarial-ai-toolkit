import argparse
import os
import sys
import numpy as np
import tensorflow as tf

from src.data_loader import DataLoader
from src.models.nids import LinearDetector, DeepDetector
from src.attacks.engine import AdversarialEngine
from src.models.ocr import CaptchaOCR

# ASCII Art for Educational Flair
BANNER = r"""
   _      _                      _       _   
  /_\  __| |_   _____ _ __ ___  /_\     (_)  
 //_\\/ _` \ \ / / _ \ '__/ __|//_\\    | |  
/  _  \ (_| |\ V /  __/ |  \__ \  _  \ _ | |  
\_/ \_/\__,_| \_/ \___|_|  |___/_/ \_(_)_|_|  
                                             
      Security Toolkit - Educational Edition
"""

def print_banner():
    print(BANNER)
    print("-" * 60)

def train_nids_demo(loader, epochs=5):
    print("\n" + "="*40)
    print("PHASE 1: NIDS Training (Linear vs Deep)")
    print("="*40)
    
    X_train, X_test, y_train, y_test = loader.load_kdd99()
    loader.analyze_distribution(y_train, y_test)
    
    # 1. Baseline: Linear Model
    linear_model = LinearDetector()
    linear_model.train(X_train, y_train, epochs=epochs)
    loss_lin, acc_lin = linear_model.evaluate(X_test, y_test)
    
    # 2. Advanced: Deep Model
    deep_model = DeepDetector()
    deep_model.train(X_train, y_train, epochs=epochs)
    loss_deep, acc_deep = deep_model.evaluate(X_test, y_test)
    
    print("\n[Comparison Result]")
    print(f"   Linear Model Accuracy: {acc_lin:.4f}")
    print(f"   Deep Model Accuracy:   {acc_deep:.4f}")
    
    if acc_deep > acc_lin:
        print("   >> Insight: Deep Neural Networks usually capture complex patterns better.")
    else:
        print("   >> Insight: Sometimes simpler models work just as well (Occam's Razor).")
        
    return linear_model, deep_model, X_test, y_test

def attack_nids_demo(linear_model, deep_model, X_test, y_test):
    print("\n" + "="*40)
    print("PHASE 2: Adversarial Attacks & Transferability")
    print("="*40)
    
    # Select a few malicious samples to mask
    malicious_indices = np.where(y_test == 1)[0]
    if len(malicious_indices) == 0:
        print("No malicious samples to attack!")
        return
        
    sample_idx = malicious_indices[:100] # Attack 100 samples
    X_target = X_test[sample_idx]
    y_target = y_test[sample_idx]
    
    engine = AdversarialEngine(target_model=deep_model)
    
    # A. FGSM Attack
    print("\n[Attack] Running FGSM (Fast Gradient Sign Method)...")
    X_adv_fgsm = engine.generate(X_target, y_target, method='fgsm', eps=0.2)
    
    print("   Evaluating Transferability (Source: Deep -> Target: Linear)...")
    engine.evaluate_transferability(X_adv_fgsm, y_target, other_model=linear_model)
    
    # B. PGD Attack
    print("\n[Attack] Running PGD (Projected Gradient Descent)...")
    X_adv_pgd = engine.generate(X_target, y_target, method='pgd', eps=0.2, steps=10)
    
    print("   Evaluating Transferability (Source: Deep -> Target: Linear)...")
    engine.evaluate_transferability(X_adv_pgd, y_target, other_model=linear_model)
    
    # C. Feature Analysis
    engine.report_perturbation(X_target, X_adv_pgd)

def train_captcha_demo(loader, epochs=5):
    print("\n" + "="*40)
    print("PHASE 3: CAPTCHA Solver (OCR)")
    print("="*40)
    
    samples_dir = loader.find_captcha_samples()
    if not samples_dir:
        print("[Warning] No CAPTCHA samples found. Skipping OCR training.")
        print("   >> Tip: Place 'samples/' folder with images in the project root or Downloads.")
        return

    ocr = CaptchaOCR()
    ocr.train(samples_dir, epochs=epochs)
    
    # Simple Inference Test on first image found
    import glob
    images = glob.glob(os.path.join(samples_dir, "*.png"))
    if images:
        test_img = images[0]
        pred_text = ocr.predict(test_img)
        print(f"\n[Test] Image: {os.path.basename(test_img)}")
        print(f"       Prediction: {pred_text}")
    
    return ocr

def main():
    parser = argparse.ArgumentParser(description="Adversarial AI Security Toolkit")
    parser.add_argument('--mode', type=str, default='demo_all', 
                        choices=['train_nids', 'attack_nids', 'train_captcha', 'demo_all'],
                        help="Mode of operation")
    parser.add_argument('--epochs', type=int, default=5, help="Number of training epochs")
    
    args = parser.parse_args()
    print_banner()
    
    loader = DataLoader() # Checks for data availability
    
    if args.mode == 'train_nids':
        train_nids_demo(loader, args.epochs)
    
    elif args.mode == 'attack_nids':
        # Requires models to be trained, but for simplicity we'll just train them fresh here
        print("[Info] Training models first to have something to attack...")
        lin, deep, X, y = train_nids_demo(loader, epochs=2) # Fast train
        attack_nids_demo(lin, deep, X, y)
        
    elif args.mode == 'train_captcha':
        train_captcha_demo(loader, args.epochs)
        
    elif args.mode == 'demo_all':
        lin, deep, X, y = train_nids_demo(loader, args.epochs)
        attack_nids_demo(lin, deep, X, y)
        train_captcha_demo(loader, args.epochs)

if __name__ == "__main__":
    main()
