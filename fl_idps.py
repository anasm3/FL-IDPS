# FL-IDPS: Federated Deep Learning Intrusion Detection and Prevention System
# Main implementation for the research paper

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

# ============================================
# FedDLMIDPSM Model Architecture
# ============================================

def create_federated_model(input_dim: int = 46, num_classes: int = 8) -> keras.Model:
    """
    Creates the Federated Deep Learning Multilayer Perceptron IDPS Model (FedDLMIDPSM)
    
    Args:
        input_dim: Number of input features (default: 46 for CICIoT2023)
        num_classes: Number of output classes (8 for multiclass, 1 for binary)
    
    Returns:
        Compiled Keras model
    """
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(input_dim,)),
        
        # Hidden Layer 1: 256 neurons
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.BatchNormalization(),
        
        # Hidden Layer 2: 128 neurons
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.BatchNormalization(),
        
        # Hidden Layer 3: 64 neurons
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.BatchNormalization(),
        
        # Hidden Layer 4: 32 neurons
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        
        # Hidden Layer 5: 16 neurons
        layers.Dense(16, activation='relu'),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax' if num_classes > 1 else 'sigmoid')
    ])
    
    # Compile model
    if num_classes > 1:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    else:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
    
    return model


# ============================================
# Differential Privacy Implementation
# ============================================

class DifferentialPrivacy:
    """
    Implements Local Differential Privacy using Gaussian mechanism
    """
    
    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5, clip_norm: float = 1.0):
        """
        Args:
            epsilon: Privacy budget (lower = more privacy)
            delta: Probability of privacy breach
            clip_norm: Maximum L2 norm for gradient clipping
        """
        self.epsilon = epsilon
        self.delta = delta
        self.clip_norm = clip_norm
        self.sigma = self._compute_noise_multiplier()
    
    def _compute_noise_multiplier(self) -> float:
        """Compute noise standard deviation based on privacy parameters"""
        return np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
    
    def clip_gradients(self, gradients: List[np.ndarray]) -> List[np.ndarray]:
        """Clip gradients to bound sensitivity"""
        clipped = []
        for grad in gradients:
            norm = np.linalg.norm(grad)
            if norm > self.clip_norm:
                grad = grad * (self.clip_norm / norm)
            clipped.append(grad)
        return clipped
    
    def add_noise(self, gradients: List[np.ndarray]) -> List[np.ndarray]:
        """Add calibrated Gaussian noise to gradients"""
        noisy_gradients = []
        for grad in gradients:
            noise = np.random.normal(0, self.sigma * self.clip_norm, grad.shape)
            noisy_gradients.append(grad + noise)
        return noisy_gradients
    
    def privatize(self, gradients: List[np.ndarray]) -> List[np.ndarray]:
        """Apply full differential privacy: clip then add noise"""
        clipped = self.clip_gradients(gradients)
        return self.add_noise(clipped)


# ============================================
# Gradient Compression (Top-K Sparsification)
# ============================================

class GradientCompressor:
    """
    Implements Top-K gradient compression with error feedback
    """
    
    def __init__(self, compression_ratio: float = 0.1):
        """
        Args:
            compression_ratio: Fraction of gradients to keep (0.1 = 10%)
        """
        self.compression_ratio = compression_ratio
        self.error_feedback = {}
    
    def compress(self, gradients: List[np.ndarray], client_id: int) -> List[np.ndarray]:
        """
        Apply Top-K sparsification with error feedback
        """
        compressed = []
        
        for i, grad in enumerate(gradients):
            # Add error feedback from previous round
            key = (client_id, i)
            if key in self.error_feedback:
                grad = grad + self.error_feedback[key]
            
            # Flatten gradient
            flat = grad.flatten()
            k = int(len(flat) * self.compression_ratio)
            k = max(1, k)  # Keep at least 1 element
            
            # Get top-k indices
            top_k_indices = np.argsort(np.abs(flat))[-k:]
            
            # Create sparse gradient
            sparse = np.zeros_like(flat)
            sparse[top_k_indices] = flat[top_k_indices]
            
            # Store error for next round
            self.error_feedback[key] = (flat - sparse).reshape(grad.shape)
            
            compressed.append(sparse.reshape(grad.shape))
        
        return compressed
    
    def decompress(self, gradients: List[np.ndarray]) -> List[np.ndarray]:
        """Decompress is identity for Top-K"""
        return gradients


# ============================================
# Federated Learning Server
# ============================================

class FederatedServer:
    """
    Central aggregation server for federated learning
    """
    
    def __init__(self, model: keras.Model, num_clients: int = 10):
        self.global_model = model
        self.num_clients = num_clients
        self.round_history = []
    
    def get_global_weights(self) -> List[np.ndarray]:
        """Get current global model weights"""
        return self.global_model.get_weights()
    
    def federated_averaging(self, client_updates: List[List[np.ndarray]], 
                           client_sizes: List[int]) -> None:
        """
        Aggregate client updates using FedAvg algorithm
        
        Args:
            client_updates: List of weight updates from each client
            client_sizes: Number of samples at each client (for weighting)
        """
        total_samples = sum(client_sizes)
        
        # Initialize aggregated weights
        aggregated = [np.zeros_like(w) for w in self.global_model.get_weights()]
        
        # Weighted average
        for client_weights, num_samples in zip(client_updates, client_sizes):
            weight = num_samples / total_samples
            for i, w in enumerate(client_weights):
                aggregated[i] += weight * w
        
        # Update global model
        self.global_model.set_weights(aggregated)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate global model on test data"""
        loss, accuracy = self.global_model.evaluate(X_test, y_test, verbose=0)
        y_pred = np.argmax(self.global_model.predict(X_test, verbose=0), axis=1)
        
        return {
            'loss': loss,
            'accuracy': accuracy,
            'predictions': y_pred,
            'report': classification_report(y_test, y_pred, output_dict=True)
        }


# ============================================
# Federated Learning Client (Edge Node)
# ============================================

class FederatedClient:
    """
    Edge node client for local training and inference
    """
    
    def __init__(self, client_id: int, model: keras.Model, 
                 dp: DifferentialPrivacy = None,
                 compressor: GradientCompressor = None):
        self.client_id = client_id
        self.model = model
        self.dp = dp
        self.compressor = compressor
    
    def set_weights(self, weights: List[np.ndarray]) -> None:
        """Update local model with global weights"""
        self.model.set_weights(weights)
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              epochs: int = 5, batch_size: int = 256) -> List[np.ndarray]:
        """
        Train local model and return weight updates
        """
        # Store initial weights
        initial_weights = [w.copy() for w in self.model.get_weights()]
        
        # Local training
        self.model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0)
        
        # Compute weight updates (delta)
        updates = []
        for init, final in zip(initial_weights, self.model.get_weights()):
            updates.append(final - init)
        
        # Apply differential privacy if enabled
        if self.dp is not None:
            updates = self.dp.privatize(updates)
        
        # Apply compression if enabled
        if self.compressor is not None:
            updates = self.compressor.compress(updates, self.client_id)
        
        # Return final weights (not deltas for FedAvg)
        return [init + upd for init, upd in zip(initial_weights, updates)]
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions for intrusion detection"""
        return np.argmax(self.model.predict(X, verbose=0), axis=1)


# ============================================
# Data Partitioning for Non-IID Distribution
# ============================================

def create_non_iid_partitions(X: np.ndarray, y: np.ndarray, 
                               num_clients: int = 10, 
                               alpha: float = 0.5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create Non-IID data partitions using Dirichlet distribution
    
    Args:
        X: Features
        y: Labels
        num_clients: Number of clients
        alpha: Dirichlet concentration parameter (lower = more non-IID)
    
    Returns:
        List of (X, y) tuples for each client
    """
    num_classes = len(np.unique(y))
    client_data = [[] for _ in range(num_clients)]
    
    # For each class, distribute samples according to Dirichlet
    for c in range(num_classes):
        idx = np.where(y == c)[0]
        np.random.shuffle(idx)
        
        # Sample proportions from Dirichlet
        proportions = np.random.dirichlet([alpha] * num_clients)
        proportions = (proportions * len(idx)).astype(int)
        
        # Distribute samples
        start = 0
        for client_id, num_samples in enumerate(proportions):
            client_data[client_id].extend(idx[start:start + num_samples])
            start += num_samples
    
    # Create client datasets
    partitions = []
    for client_id in range(num_clients):
        indices = np.array(client_data[client_id])
        if len(indices) > 0:
            partitions.append((X[indices], y[indices]))
        else:
            partitions.append((np.array([]), np.array([])))
    
    return partitions


# ============================================
# Intrusion Prevention System (IPS)
# ============================================

class IntrusionPreventionSystem:
    """
    IPS component for threat mitigation based on DLMIDPSM predictions
    """
    
    ATTACK_CLASSES = {
        0: 'Benign',
        1: 'DDoS',
        2: 'DoS',
        3: 'MITM',
        4: 'Mirai',
        5: 'Recon',
        6: 'Spoofing',
        7: 'Web-based'
    }
    
    def __init__(self):
        self.blocked_ips = set()
        self.alerts = []
    
    def take_action(self, prediction: int, source_ip: str = None) -> str:
        """
        Execute prevention action based on detected attack type
        """
        attack_type = self.ATTACK_CLASSES.get(prediction, 'Unknown')
        
        if prediction == 0:  # Benign
            return "ALLOW"
        
        action = ""
        
        if prediction in [1, 2]:  # DDoS/DoS
            action = f"BLOCK IP {source_ip}, RATE_LIMIT"
            if source_ip:
                self.blocked_ips.add(source_ip)
                # In real implementation: os.system(f"iptables -A INPUT -s {source_ip} -j DROP")
        
        elif prediction == 3:  # MITM
            action = "TERMINATE_CONNECTION, ALERT_ADMIN"
        
        elif prediction == 4:  # Mirai
            action = f"QUARANTINE_DEVICE {source_ip}, BLOCK_C2"
            if source_ip:
                self.blocked_ips.add(source_ip)
        
        elif prediction == 5:  # Recon
            action = "LOG, MONITOR, HONEYPOT_REDIRECT"
        
        elif prediction == 6:  # Spoofing
            action = "DROP_PACKET, VERIFY_ARP"
        
        elif prediction == 7:  # Web-based
            action = "BLOCK_REQUEST, WAF_ALERT"
        
        self.alerts.append({
            'attack_type': attack_type,
            'source_ip': source_ip,
            'action': action
        })
        
        return action
    
    def get_statistics(self) -> Dict:
        """Get IPS statistics"""
        return {
            'blocked_ips': len(self.blocked_ips),
            'total_alerts': len(self.alerts),
            'alerts_by_type': pd.Series([a['attack_type'] for a in self.alerts]).value_counts().to_dict()
        }


# ============================================
# Main FL-IDPS Training Loop
# ============================================

def train_fl_idps(X_train: np.ndarray, y_train: np.ndarray,
                  X_test: np.ndarray, y_test: np.ndarray,
                  num_clients: int = 10,
                  num_rounds: int = 100,
                  local_epochs: int = 5,
                  epsilon: float = 1.0,
                  compression_ratio: float = 0.1) -> Tuple[keras.Model, List[Dict]]:
    """
    Main federated learning training loop for FL-IDPS
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        num_clients: Number of edge nodes
        num_rounds: Number of federated rounds
        local_epochs: Local training epochs per round
        epsilon: Differential privacy budget
        compression_ratio: Gradient compression ratio
    
    Returns:
        Trained global model and training history
    """
    print("=" * 60)
    print("FL-IDPS: Federated Deep Learning IDPS Training")
    print("=" * 60)
    
    num_classes = len(np.unique(y_train))
    input_dim = X_train.shape[1]
    
    # Create global model
    global_model = create_federated_model(input_dim, num_classes)
    
    # Initialize server
    server = FederatedServer(global_model, num_clients)
    
    # Create differential privacy and compressor
    dp = DifferentialPrivacy(epsilon=epsilon) if epsilon < float('inf') else None
    compressor = GradientCompressor(compression_ratio)
    
    # Create clients
    clients = []
    for i in range(num_clients):
        client_model = create_federated_model(input_dim, num_classes)
        clients.append(FederatedClient(i, client_model, dp, compressor))
    
    # Partition data (Non-IID)
    partitions = create_non_iid_partitions(X_train, y_train, num_clients, alpha=0.5)
    
    # Training history
    history = []
    
    print(f"\nConfiguration:")
    print(f"  - Clients: {num_clients}")
    print(f"  - Rounds: {num_rounds}")
    print(f"  - Local Epochs: {local_epochs}")
    print(f"  - Privacy Budget (ε): {epsilon}")
    print(f"  - Compression Ratio: {compression_ratio}")
    print(f"  - Input Features: {input_dim}")
    print(f"  - Classes: {num_classes}")
    print()
    
    # Federated training loop
    for round_num in range(num_rounds):
        # Get global weights
        global_weights = server.get_global_weights()
        
        # Client updates
        client_updates = []
        client_sizes = []
        
        for client_id, client in enumerate(clients):
            X_client, y_client = partitions[client_id]
            
            if len(X_client) == 0:
                continue
            
            # Update local model with global weights
            client.set_weights(global_weights)
            
            # Local training
            updates = client.train(X_client, y_client, epochs=local_epochs)
            client_updates.append(updates)
            client_sizes.append(len(X_client))
        
        # Aggregate updates
        server.federated_averaging(client_updates, client_sizes)
        
        # Evaluate
        if (round_num + 1) % 10 == 0 or round_num == 0:
            metrics = server.evaluate(X_test, y_test)
            history.append({
                'round': round_num + 1,
                'accuracy': metrics['accuracy'],
                'loss': metrics['loss']
            })
            print(f"Round {round_num + 1:3d}/{num_rounds} - "
                  f"Accuracy: {metrics['accuracy']:.4f} - "
                  f"Loss: {metrics['loss']:.4f}")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    
    # Final evaluation
    final_metrics = server.evaluate(X_test, y_test)
    print(f"\nFinal Test Accuracy: {final_metrics['accuracy']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, final_metrics['predictions']))
    
    return server.global_model, history


# ============================================
# Visualization Functions
# ============================================

def plot_training_history(history: List[Dict], save_path: str = None):
    """Plot training convergence"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    rounds = [h['round'] for h in history]
    accuracy = [h['accuracy'] for h in history]
    loss = [h['loss'] for h in history]
    
    ax1.plot(rounds, accuracy, 'b-o')
    ax1.set_xlabel('Federated Round')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('FL-IDPS Training Accuracy')
    ax1.grid(True)
    
    ax2.plot(rounds, loss, 'r-o')
    ax2.set_xlabel('Federated Round')
    ax2.set_ylabel('Loss')
    ax2.set_title('FL-IDPS Training Loss')
    ax2.grid(True)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                          class_names: List[str], save_path: str = None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.title('FL-IDPS Multiclass Classification Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


# ============================================
# Example Usage
# ============================================

if __name__ == "__main__":
    print("FL-IDPS: Federated Deep Learning Intrusion Detection and Prevention System")
    print("=" * 70)
    
    # For demonstration, create synthetic data
    # In practice, load CICIoT2023 dataset from CSV files
    print("\nGenerating synthetic demo data...")
    
    np.random.seed(42)
    n_samples = 10000
    n_features = 46
    n_classes = 8
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)
    
    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train FL-IDPS
    model, history = train_fl_idps(
        X_train, y_train, X_test, y_test,
        num_clients=10,
        num_rounds=50,
        local_epochs=5,
        epsilon=1.0,
        compression_ratio=0.1
    )
    
    # Plot results
    plot_training_history(history)
    
    # Test IPS
    print("\n" + "=" * 70)
    print("Testing Intrusion Prevention System")
    print("=" * 70)
    
    ips = IntrusionPreventionSystem()
    predictions = np.argmax(model.predict(X_test[:10], verbose=0), axis=1)
    
    for i, pred in enumerate(predictions):
        action = ips.take_action(pred, f"192.168.1.{i+1}")
        print(f"Sample {i+1}: {IntrusionPreventionSystem.ATTACK_CLASSES[pred]} -> {action}")
    
    print("\nIPS Statistics:", ips.get_statistics())
    print("\nFL-IDPS Demo Complete!")
