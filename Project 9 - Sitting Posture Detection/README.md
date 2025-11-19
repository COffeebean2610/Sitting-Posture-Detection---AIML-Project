# Real-Time Human Posture Detection & Movement Analysis Using Deep Learning

This repository provides an advanced, open-source solution for **real-time posture detection**, **posture classification**, and **movement sequence analysis** using a hybrid deep-learning architecture combining **CNN, RNN, LSTM, Autoencoders (AE), and Variational Autoencoders (VAE)**.

The system identifies human keypoints, evaluates posture quality, and analyzes body movement patterns over time. It is suitable for applications in ergonomics, fitness tracking, physiotherapy, healthcare monitoring, and smart surveillance.

---

## Key Features

- **Hybrid Deep Learning Architecture**  
  Uses CNN for feature extraction, RNN/LSTM for temporal analysis, AE for noise reduction, and VAE for synthetic data generation.

- **Real-time Posture Detection**  
  Detects posture through keypoint extraction and classifies it as correct or incorrect.

- **Movement Sequence Analysis**  
  LSTM models predict slouching patterns and abnormal movements over time.

- **Noise Reduction & Compression**  
  Autoencoders stabilize pose detection even under low-light or noisy frames.

- **Synthetic Pose Generation (VAE)**  
  Improves dataset balance by generating realistic posture variations.

- **Applications**  
  Ergonomics, office monitoring, physiotherapy, fitness posture correction, and fall-risk detection.

---

## Built With

- Python  
- OpenCV  
- MediaPipe / OpenPose  
- TensorFlow / Keras  
- NumPy, Pandas  
- Scikit-Learn  
- Matplotlib / Seaborn  
- **CNN, RNN, LSTM, AE, VAE**

---

# Architecture

This project integrates multiple deep learning components into one pipeline:

### 1. **CNN Module**  
Extracts human body keypoints and skeletal features from frames.

### 2. **RNN / LSTM Module**  
Processes sequential movement patterns for detecting slouching, bending, or posture shifts.

### 3. **Autoencoder (AE)**  
Reduces noise and compresses feature vectors for stable detection.

### 4. **Variational Autoencoder (VAE)**  
Generates synthetic training samples to improve generalization and balance rare posture classes.

### 5. **Classification Layer**  
Outputs posture labels such as:  
- `correct_posture`  
- `incorrect_posture`  
- `slouching`  
- `bending`  

---

# Getting Started

## Prerequisites
- Python 3.9+
- NVIDIA GPU recommended for RNN/VAE training

---

## Installation

### Clone the repository
```bash
git clone https://github.com/<your-username>/PostureDetectionSystem.git
cd PostureDetectionSystem
```
### Setup & Usage

## Create Virtual Environment
```bash
python -m venv venv
.\venv\Scripts\activate        # Windows
source venv/bin/activate       # Linux / MacOS
```
## Install Dependencies
```bash
pip install -r requirements.txt
```
## Run the Program
## Real-time Posture Detection
```
python app.py
```
## Train the Model

```
python train.py
```
Generate Synthetic Data (VAE)
```
python generate_synthetic.py
```
Project Structure
css
```
├── models/
│   ├── cnn_model.h5
│   ├── lstm_model.h5
│   ├── ae_model.h5
│   └── vae_model.h5
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
│
├── src/
│   ├── cnn_module.py
│   ├── rnn_lstm_module.py
│   ├── autoencoder.py
│   ├── vae.py
│   └── utils.py
│
├── results/
├── train.py
├── app.py
├── requirements.txt
└── README.md
```
## Model Results (Example)
```
Metric	Value
Accuracy	94.8%
Precision	0.92
Recall	0.95
F1 Score	0.93
```

Graphs (accuracy, loss, precision-recall) will be saved in the results/ directory after training.

## About
This project was developed by Samradni Ashok Dahiphale as part of a deep-learning research initiative focused on multimodal posture analysis using CNN, RNN/LSTM, Autoencoders (AE), and Variational Autoencoders (VAE).

## Sources
OpenPose / MediaPipe

Autoencoder (Hinton et al.)

Variational Autoencoder (Kingma & Welling)

LSTM (Hochreiter & Schmidhuber)

Movement & Posture Analysis Research Papers

## License
This project is licensed under the MIT License.

