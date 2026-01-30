import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

def load_kdd99(filepath):
    """
    Loads and preprocesses the KDD Cup 99 dataset.
    
    Args:
        filepath (str): Path to the kddcup99.csv file.
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler, le_dict)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")

    print(f"Loading dataset from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Feature columns based on the notebook analysis
    # Assuming standard column names or no header, but notebook implies headers might exist or be inferable.
    # The snippet showed 'duration', 'protocol_type', etc.
    # We will assume the file has headers as per the notebook display found.
    
    feature_cols = df.columns[:-1]
    label_col = df.columns[-1]
    
    X = df[feature_cols].copy()
    y_raw = df[label_col].values
    
    # Categorical columns
    cat_cols = ['protocol_type', 'service', 'flag']
    le_dict = {}
    
    for col in cat_cols:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            le_dict[col] = le
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)
    
    # Label binary mapping (DoS vs Normal/Other)
    dos_labels = ["back", "land", "neptune", "pod", "smurf", "teardrop"]
    y_binary = np.array([1 if label in dos_labels else 0 for label in y_raw])
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_binary, test_size=0.1, random_state=42, stratify=y_binary
    )
    
    return X_train, X_test, y_train, y_test, scaler, le_dict


def generate_synthetic_kdd99(n_samples=1000):
    """
    Generates synthetic KDD99-like data for demonstration purposes.
    """
    print("Generating synthetic KDD99 data...")
    # 41 features, similar to KDD99 structure
    # Generating random feature data
    X = np.random.randn(n_samples, 41)
    
    # Generating binary labels (0: Normal, 1: DoS)
    # Making it somewhat separable but noisy
    weights = np.random.randn(41)
    logits = np.dot(X, weights)
    probs = 1 / (1 + np.exp(-logits))
    y = (probs > 0.5).astype(int)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, None, None

def preprocess_image(image_path, target_size=(128, 64)):
    """Placeholder for CAPTCHA image preprocessing."""
    # To be implemented with PIL/OpenCV
    pass
