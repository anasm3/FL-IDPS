# CICIoT2023 Dataset Loader for FL-IDPS
# Loads and preprocesses the CICIoT2023 dataset for federated learning

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import os
import glob
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')


# ============================================
# Attack Type Mappings
# ============================================

ATTACK_CATEGORIES = {
    # Benign
    'BenignTraffic': 'Benign',
    
    # DDoS Attacks
    'DDoS-ACK_Fragmentation': 'DDoS',
    'DDoS-HTTP_Flood': 'DDoS',
    'DDoS-ICMP_Flood': 'DDoS',
    'DDoS-ICMP_Fragmentation': 'DDoS',
    'DDoS-PSHACK_Flood': 'DDoS',
    'DDoS-RSTFINFlood': 'DDoS',
    'DDoS-SYN_Flood': 'DDoS',
    'DDoS-SlowLoris': 'DDoS',
    'DDoS-SynonymousIP_Flood': 'DDoS',
    'DDoS-TCP_Flood': 'DDoS',
    'DDoS-UDP_Flood': 'DDoS',
    'DDoS-UDP_Fragmentation': 'DDoS',
    
    # DoS Attacks
    'DoS-HTTP_Flood': 'DoS',
    'DoS-SYN_Flood': 'DoS',
    'DoS-TCP_Flood': 'DoS',
    'DoS-UDP_Flood': 'DoS',
    
    # MITM
    'MITM-ArpSpoofing': 'MITM',
    
    # Mirai Botnet
    'Mirai-greeth_flood': 'Mirai',
    'Mirai-greip_flood': 'Mirai',
    'Mirai-udpplain': 'Mirai',
    
    # Reconnaissance
    'Recon-HostDiscovery': 'Recon',
    'Recon-OSScan': 'Recon',
    'Recon-PingSweep': 'Recon',
    'Recon-PortScan': 'Recon',
    
    # Spoofing
    'DNS_Spoofing': 'Spoofing',
    
    # Web-based Attacks
    'BrowserHijacking': 'Web-based',
    'CommandInjection': 'Web-based',
    'SqlInjection': 'Web-based',
    'Uploading_Attack': 'Web-based',
    'VulnerabilityScan': 'Web-based',
    'XSS': 'Web-based',
    'Backdoor_Malware': 'Web-based',
    'DictionaryBruteForce': 'Web-based'
}

CLASS_LABELS = ['Benign', 'DDoS', 'DoS', 'MITM', 'Mirai', 'Recon', 'Spoofing', 'Web-based']


# ============================================
# Dataset Loading Functions
# ============================================

def load_merged_csv(data_path: str, num_files: int = None) -> pd.DataFrame:
    """
    Load CICIoT2023 merged CSV files
    
    Args:
        data_path: Path to the MERGED_CSV folder
        num_files: Number of files to load (None = all)
    
    Returns:
        Combined DataFrame
    """
    csv_files = sorted(glob.glob(os.path.join(data_path, "Merged*.csv")))
    
    if num_files:
        csv_files = csv_files[:num_files]
    
    print(f"Loading {len(csv_files)} CSV files...")
    
    dfs = []
    for i, file in enumerate(csv_files):
        print(f"  Loading {os.path.basename(file)} ({i+1}/{len(csv_files)})")
        df = pd.read_csv(file, low_memory=False)
        dfs.append(df)
    
    combined = pd.concat(dfs, ignore_index=True)
    print(f"Total samples loaded: {len(combined):,}")
    
    return combined


def preprocess_data(df: pd.DataFrame, 
                    target_column: str = 'label',
                    apply_smote: bool = False,
                    sample_size: int = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Preprocess CICIoT2023 dataset
    
    Args:
        df: Raw DataFrame
        target_column: Name of label column
        apply_smote: Whether to apply SMOTE for class balancing
        sample_size: Maximum samples to use (for memory constraints)
    
    Returns:
        X (features), y (labels), feature_names
    """
    print("\nPreprocessing data...")
    
    # Sample if needed
    if sample_size and len(df) > sample_size:
        print(f"  Sampling {sample_size:,} from {len(df):,} samples")
        df = df.sample(n=sample_size, random_state=42)
    
    # Map detailed labels to categories
    if target_column in df.columns:
        df['category'] = df[target_column].map(ATTACK_CATEGORIES)
        df = df.dropna(subset=['category'])
        target = 'category'
    else:
        print(f"  Warning: Target column '{target_column}' not found")
        return None, None, None
    
    print(f"  Class distribution:")
    print(df['category'].value_counts())
    
    # Separate features and labels
    exclude_cols = [target_column, 'category', 'Unnamed: 0', 'Flow ID', 
                    'Src IP', 'Dst IP', 'Timestamp']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df['category'].copy()
    
    # Handle missing values
    print("  Handling missing values...")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    
    # Convert to numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    X = X.fillna(0)
    
    # Encode labels
    print("  Encoding labels...")
    le = LabelEncoder()
    le.fit(CLASS_LABELS)  # Ensure consistent ordering
    y_encoded = le.transform(y)
    
    # Scale features
    print("  Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply SMOTE if requested
    if apply_smote:
        print("  Applying SMOTE for class balancing...")
        smote = SMOTE(random_state=42)
        X_scaled, y_encoded = smote.fit_resample(X_scaled, y_encoded)
    
    print(f"  Final shape: X={X_scaled.shape}, y={y_encoded.shape}")
    
    return X_scaled, y_encoded, feature_cols


def prepare_federated_data(X: np.ndarray, y: np.ndarray,
                           num_clients: int = 10,
                           test_size: float = 0.2,
                           alpha: float = 0.5) -> Tuple:
    """
    Prepare data for federated learning with Non-IID distribution
    
    Args:
        X, y: Features and labels
        num_clients: Number of federated clients
        test_size: Fraction for testing
        alpha: Dirichlet concentration (lower = more non-IID)
    
    Returns:
        X_train, X_test, y_train, y_test, client_partitions
    """
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    print(f"\nTrain samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")
    
    # Create Non-IID partitions
    print(f"\nCreating {num_clients} Non-IID partitions (α={alpha})...")
    
    num_classes = len(np.unique(y_train))
    client_data = [[] for _ in range(num_clients)]
    
    for c in range(num_classes):
        idx = np.where(y_train == c)[0]
        np.random.shuffle(idx)
        
        proportions = np.random.dirichlet([alpha] * num_clients)
        proportions = (proportions * len(idx)).astype(int)
        
        start = 0
        for client_id, num_samples in enumerate(proportions):
            client_data[client_id].extend(idx[start:start + num_samples])
            start += num_samples
    
    client_partitions = []
    for client_id in range(num_clients):
        indices = np.array(client_data[client_id])
        if len(indices) > 0:
            client_partitions.append((X_train[indices], y_train[indices]))
            print(f"  Client {client_id}: {len(indices):,} samples")
        else:
            client_partitions.append((np.array([]), np.array([])))
    
    return X_train, X_test, y_train, y_test, client_partitions


# ============================================
# Example Usage
# ============================================

if __name__ == "__main__":
    print("=" * 60)
    print("CICIoT2023 Dataset Loader for FL-IDPS")
    print("=" * 60)
    
    # Example: Download instructions
    print("""
To use this loader:

1. Download the CICIoT2023 dataset from:
   http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/CSV/MERGED_CSV/

2. Place the Merged*.csv files in a folder, e.g., './data/CICIoT2023/'

3. Run:
   
   from data_loader import load_merged_csv, preprocess_data, prepare_federated_data
   
   # Load data
   df = load_merged_csv('./data/CICIoT2023/', num_files=5)
   
   # Preprocess
   X, y, features = preprocess_data(df, sample_size=100000)
   
   # Prepare for federated learning
   X_train, X_test, y_train, y_test, partitions = prepare_federated_data(
       X, y, num_clients=10, alpha=0.5
   )
   
   # Use with FL-IDPS
   from fl_idps import train_fl_idps
   model, history = train_fl_idps(X_train, y_train, X_test, y_test)
""")
    
    # Create synthetic demo data for testing
    print("\n" + "=" * 60)
    print("Creating synthetic demo data for testing...")
    print("=" * 60)
    
    np.random.seed(42)
    n_samples = 5000
    n_features = 46
    
    # Create synthetic features
    X = np.random.randn(n_samples, n_features)
    
    # Create imbalanced labels (similar to CICIoT2023)
    class_probs = [0.0237, 0.7195, 0.1630, 0.0063, 0.0555, 0.0064, 0.0256, 0.0]  # Web-based merged with others
    class_probs = np.array(class_probs)
    class_probs[-1] = 1 - class_probs[:-1].sum()  # Ensure sums to 1
    y = np.random.choice(len(CLASS_LABELS), size=n_samples, p=class_probs)
    
    # Prepare federated data
    result = prepare_federated_data(X, y, num_clients=10, alpha=0.5)
    X_train, X_test, y_train, y_test, partitions = result
    
    print("\nDemo data created successfully!")
    print(f"Features: {n_features}")
    print(f"Classes: {len(CLASS_LABELS)}")
