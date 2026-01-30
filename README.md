# Adversarial AI & Network Security Toolkit

## Project Overview
**Adversarial AI & Network Security Toolkit** is a modular Python project designed to demonstrate advanced competencies in **AI for Cybersecurity**. It synthesizes concepts from Network Intrusion Detection Systems (NIDS), Adversarial Machine Learning, and Computer Vision.

The project highlights the dual nature of AI in security:
*   **Blue Teaming**: Building robust defense systems (Neural Network-based NIDS).
*   **Red Teaming**: Simulating advanced evasion attacks to test model robustness.

This toolkit serves as a portfolio piece demonstrating:
*   **Deep Learning for Threat Detection**: MLP neural networks for detecting DoS attacks (KDD99 dataset).
*   **Adversarial ML**: Implementation of FGSM (Fast Gradient Sign Method) and PGD attacks on tabular data.
*   **Computer Vision**: CNN architecture for Optical Character Recognition (CAPTCHA solving).

## Key Features

*   **Robust NIDS Module**:
    *   Implements a Neural Network (Keras) for binary classification (DoS vs Normal).
    *   Handles data preprocessing, scaling, and categorical encoding.
*   **Adversarial Attack Engine**:
    *   `TabularAttacker` class generating adversarial examples for integer/continuous feature sets.
    *   Demonstrates model vulnerability by lowering detection rates via gradient-based perturbations.
*   **CAPTCHA Breaker Core**:
    *   Modular `CaptchaSolver` class defining a CNN architecture for sequence recognition (OCR).
    *   Ready for integration with synthetic or real-world CAPTCHA datasets.

## Technologies Used

*   **Core**: Python 3.x
*   **Deep Learning**: TensorFlow / Keras
*   **Data Manipulation**: Pandas, NumPy
*   **Machine Learning**: Scikit-learn
*   **Visualization**: Matplotlib

## Project Structure

```
Adversarial_AI_Security_Toolkit/
├── data/                  # Data storage (KDD99, Captcha images)
├── models/                # Saved model checkpoints
├── src/                   # Source code
│   ├── attacks/           # Adversarial attack implementations
│   │   └── tabular.py     # FGSM/PGD for NIDS
│   ├── models/            # Deep Learning model definitions
│   │   ├── nids.py        # NIDS MLP
│   │   └── captcha.py     # CAPTCHA CNN
│   └── utils.py           # Data preprocessing pipelines
├── main.py                # Main orchestration/demo script
└── requirements.txt       # Dependencies
```

## Getting Started

### 1. Installation
Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Data Setup
*   **NIDS Data**: The system looks for `kddcup99.csv` in the `data/` directory. If not found, it automatically generates **synthetic data** for demonstration purposes.
*   **CAPTCHA Data**: Place sample images in `data/captcha/` for training (optional for demo).

### 3. Running the Demo
Execute the main script to train the defensive model and simulate an attack:
```bash
python main.py
```

**Expected Output**:
1.  NIDS model trains on network traffic data.
2.  Clean accuracy is reported (typically >95%).
3.  Adversarial attack is launched against the model.
4.  **Attack Success Rate** is reported, demonstrating the "Evakuation" capability.
5.  CNN Architecture summary is displayed for the Computer Vision module.

## About
This project was created to demonstrate advanced skills in **AI Security** and **Adversarial Machine Learning**. It showcases the ability to not only build high-performance AI models but also understand their vulnerabilities and test them against sophisticated threats.
