import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_kddcup99
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from PIL import Image

class DataLoader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.encoders = {}
        self.scaler = None

    def load_kdd99(self, test_size=0.2, random_state=42):
        """
        Loads KDD99 dataset with a robust fallback mechanism:
        1. Checks for local 'kddcup99.csv'
        2. Fetches via sklearn.datasets.fetch_kddcup99
        3. Generates synthetic data if all else fails
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        print("\n[Data] Attempting to load KDD Cup 99 dataset...")
        
        # 1. Check Local File
        local_path = os.path.join(self.data_dir, 'kddcup99.csv')
        download_path = os.path.join(os.path.expanduser('~'), 'Downloads', 'kddcup99.csv')
        
        df = None
        
        if os.path.exists(local_path):
            print(f"[Data] Found local file at {local_path}")
            df = pd.read_csv(local_path)
        elif os.path.exists(download_path):
            print(f"[Data] Found file in Downloads at {download_path}")
            df = pd.read_csv(download_path)
        
        if df is not None:
            return self._process_kdd_df(df, test_size, random_state)

        # 2. Sklearn Fetch
        try:
            print("[Data] Local file not found. Fetching via Scikit-Learn (this may take a moment)...")
            # subset=None loads the full dataset. subset='SA' is smaller.
            # We'll use a 10% subset pattern often found in "kddcup.data_10_percent.gz" 
            # but fetch_kddcup99() returns a bunch structure.
            kdd = fetch_kddcup99(subset=None, percent10=True, download_if_missing=True)
            
            # Convert to DataFrame for consistent processing
            df = pd.DataFrame(kdd.data, columns=[f"feature_{i}" for i in range(kdd.data.shape[1])])
            
            # In KDD99 from sklearn, features might be bytes, need decoding
            for col in df.columns:
                if df[col].dtype == object:
                     df[col] = df[col].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
            
            # Label
            labels = kdd.target
            if isinstance(labels[0], bytes):
                labels = [x.decode('utf-8') for x in labels]
            df['label'] = labels
            
            print("[Data] Scikit-Learn fetch successful.")
            return self._process_kdd_df(df, test_size, random_state, is_sklearn=True)
        except Exception as e:
            print(f"[Data] Sklearn fetch failed: {e}")

        # 3. Synthetic Fallback
        print("[Data] All load methods failed. Generating SYNTHETIC data for demonstration.")
        return self._generate_synthetic(test_size, random_state)

    def _process_kdd_df(self, df, test_size, random_state, is_sklearn=False):
        """Prepares the DataFrame for ML: Encode -> Scale -> Split."""
        print("[Data] Preprocessing dataset...")
        
        # Basic cleanup: remove dot from labels if present (e.g. 'normal.' -> 'normal')
        if 'label' in df.columns:
            df['label'] = df['label'].astype(str).str.rstrip('.')
        else:
            # Assume last column is label if not named
            df.rename(columns={df.columns[-1]: 'label'}, inplace=True)
            df['label'] = df['label'].astype(str).str.rstrip('.')

        # Separate Features and Target
        X = df.drop('label', axis=1)
        y_raw = df['label'].values

        # Encode Categorical Features
        # KDD99 usually has cols 1, 2, 3 as categorical (protocol, service, flag)
        # However, passed df might lose column names if from csv without header. 
        # We will detect object columns automatically.
        for col in X.columns:
            if X[col].dtype == 'object' or X[col].dtype.name == 'category':
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.encoders[col] = le
        
        # Define Malicious vs Normal
        # 'normal' is 0, everything else is 1 (Attack)
        y_binary = np.array([0 if x == 'normal' else 1 for x in y_raw])
        
        print(f"[Data] Class Balance - Normal: {np.sum(y_binary==0)}, Attack: {np.sum(y_binary==1)}")

        # Scale Features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_binary, test_size=test_size, random_state=random_state, stratify=y_binary
        )
        
        return X_train, X_test, y_train, y_test

    def _generate_synthetic(self, test_size, random_state):
        """Generates synthetic data mimicking KDD structure."""
        np.random.seed(random_state)
        n_samples = 5000
        n_features = 41
        
        # Generate random features
        X = np.random.randn(n_samples, n_features)
        
        # Create a simple decision boundary for synthetic labels
        # e.g., if sum of first 5 features > 1 -> Attack
        y_logits = np.sum(X[:, :5], axis=1) + np.random.normal(0, 1, n_samples)
        y = (y_logits > 1).astype(int)

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"[Data] Synthetic Class Balance - Normal: {np.sum(y==0)}, Attack: {np.sum(y==1)}")
        
        return train_test_split(X_scaled, y, test_size=test_size, random_state=random_state)

    def find_captcha_samples(self, search_roots=[".", "~/Downloads"]):
        """
        Recursively searches for a folder named 'samples' containing images.
        """
        print("\n[Data] Searching for CAPTCHA 'samples' directory...")
        potential_dirs = []
        
        for root in search_roots:
            full_root = os.path.expanduser(root)
            if not os.path.exists(full_root):
                continue
                
            for root_dir, dirs, files in os.walk(full_root):
                if 'samples' in dirs:
                    found_path = os.path.join(root_dir, 'samples')
                    # Check if it actually contains images
                    images = glob.glob(os.path.join(found_path, "*.png")) + glob.glob(os.path.join(found_path, "*.jpg"))
                    if len(images) > 0:
                        print(f"[Data] Found valid 'samples' dir at: {found_path} ({len(images)} images)")
                        return found_path
        
        print("[Data] No 'samples' directory found. Using specific fallback or none.")
        return None

    def analyze_distribution(self, y_train, y_test):
        """Educational EDA printout."""
        print("-" * 40)
        print("EDUCATIONAL EDA: Data Distribution")
        print("-" * 40)
        
        unique, counts = np.unique(y_train, return_counts=True)
        train_dist = dict(zip(unique, counts))
        print(f"Training Set: {train_dist} (0=Normal, 1=Attack)")
        
        unique_test, counts_test = np.unique(y_test, return_counts=True)
        test_dist = dict(zip(unique_test, counts_test))
        print(f"Testing Set:  {test_dist}")
        
        print(f"Total Samples: {len(y_train) + len(y_test)}")
        print("-" * 40 + "\n")
