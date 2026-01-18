# FL-IDPS: Federated Deep Learning Intrusion Detection and Prevention System

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.10+](https://img.shields.io/badge/tensorflow-2.10+-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A privacy-preserving federated deep learning framework for real-time intrusion detection and prevention in IoT networks.

## 📋 Overview

FL-IDPS implements a multi-tier security architecture that enables distributed threat detection across heterogeneous IoT environments while preserving data privacy through differential privacy mechanisms.

### Key Features

- **Federated Learning**: Distributed model training without centralizing sensitive data
- **Differential Privacy**: Formal privacy guarantees with configurable ε budget
- **Gradient Compression**: 90% communication overhead reduction via Top-K sparsification
- **Real-time Detection**: Edge-based inference with 12ms average latency
- **Intrusion Prevention**: Automated threat mitigation using iptables rules

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    CLOUD LAYER                              │
│  ┌─────────────────────────────────────────────────────┐   │
│  │         Federated Aggregation Server                │   │
│  │         - FedAvg Algorithm                          │   │
│  │         - Global Model Management                   │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              ▲
                              │ Gradient Updates (DP + Compressed)
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    EDGE LAYER                               │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐               │
│  │  Edge 1   │  │  Edge 2   │  │  Edge N   │               │
│  │ FedDLMIDP │  │ FedDLMIDP │  │ FedDLMIDP │               │
│  │   + IPS   │  │   + IPS   │  │   + IPS   │               │
│  └───────────┘  └───────────┘  └───────────┘               │
└─────────────────────────────────────────────────────────────┘
                              ▲
                              │ Network Traffic
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    IoT DEVICE LAYER                         │
│  📷 🌡️ 🔊 💡 🚗 🏥 🏭 📱                                      │
│  Cameras, Sensors, Smart Speakers, Lights, Vehicles...     │
└─────────────────────────────────────────────────────────────┘
```

## 📊 Dataset

This implementation uses the **CICIoT2023** dataset:
- **46.39 million** network flow samples
- **33 attack types** across 7 categories
- **105 IoT devices** simulated

Download: [CICIoT2023 Dataset](http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/)

### Attack Categories

| Category | Types | Samples | Percentage |
|----------|-------|---------|------------|
| DDoS | 12 | 33.38M | 71.95% |
| DoS | 4 | 7.56M | 16.30% |
| Mirai | 3 | 2.58M | 5.55% |
| Spoofing | 2 | 1.19M | 2.56% |
| Benign | 1 | 1.10M | 2.37% |
| Recon | 4 | 0.29M | 0.64% |
| MITM | 1 | 0.29M | 0.63% |

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/author/fl-idps.git
cd fl-idps

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from fl_idps import train_fl_idps, create_federated_model
from data_loader import load_merged_csv, preprocess_data, prepare_federated_data

# Load and preprocess data
df = load_merged_csv('./data/CICIoT2023/', num_files=10)
X, y, features = preprocess_data(df, sample_size=100000)

# Prepare federated partitions
X_train, X_test, y_train, y_test, partitions = prepare_federated_data(
    X, y, num_clients=10, alpha=0.5
)

# Train FL-IDPS
model, history = train_fl_idps(
    X_train, y_train, X_test, y_test,
    num_clients=10,
    num_rounds=100,
    local_epochs=5,
    epsilon=1.0,           # Privacy budget
    compression_ratio=0.1  # 90% compression
)
```

### Intrusion Prevention

```python
from fl_idps import IntrusionPreventionSystem

ips = IntrusionPreventionSystem()

# Detect and prevent intrusion
prediction = model.predict(traffic_sample)
action = ips.take_action(prediction, source_ip="192.168.1.100")
# Output: "BLOCK IP 192.168.1.100, RATE_LIMIT" for DDoS
```

## 📈 Results

### Classification Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Decision Tree | 74.6% | 75.2% | 74.1% | 74.6% |
| SVM | 83.1% | 82.8% | 83.4% | 83.1% |
| DLMIDPSM (Centralized) | 85.0% | 99.0% | 84.2% | 91.1% |
| **FL-IDPS (ε=1.0)** | **82.1%** | **95.9%** | **81.5%** | **88.2%** |

### Privacy-Utility Trade-off

| Privacy (ε) | Accuracy | Privacy Level |
|-------------|----------|---------------|
| 0.5 | 80.3% | Strong |
| 1.0 | 82.1% | Moderate |
| 2.0 | 82.9% | Relaxed |
| ∞ | 84.2% | None |

## 📁 Project Structure

```
fl-idps/
├── fl_idps.py          # Main FL-IDPS implementation
├── data_loader.py      # CICIoT2023 data loader
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── examples/
    └── demo.ipynb      # Jupyter notebook demo
```

## 🔧 Configuration

```python
# Privacy settings
epsilon = 1.0          # Lower = more privacy, less accuracy
delta = 1e-5           # Probability of privacy breach
clip_norm = 1.0        # Gradient clipping threshold

# Federated settings
num_clients = 10       # Number of edge nodes
num_rounds = 100       # Federated training rounds
local_epochs = 5       # Local training epochs per round

# Compression settings
compression_ratio = 0.1  # Keep top 10% of gradients
```

## 📜 Citation

If you use this code, please cite our paper:

```bibtex
@article{author2025flidps,
  title={Federated Deep Learning Framework for Privacy-Preserving 
         Intrusion Detection and Prevention in IoT Networks: 
         A Multi-Tier Security Architecture},
  author={Author Name},
  journal={Journal Name},
  year={2025},
  doi={10.5281/zenodo.XXXXXXX}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- CICIoT2023 dataset by Canadian Institute for Cybersecurity
- Base DLMIDPSM architecture by Erskine (2025)
- Federated Learning algorithms by McMahan et al. (2017)

## 📧 Contact

For questions or collaborations, please contact: [email@university.edu](mailto:email@university.edu)
