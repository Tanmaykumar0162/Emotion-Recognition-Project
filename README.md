# 🧠 Real-Time Emotion Recognition System
**A Deep Learning & Computer Vision project for Summer Internship Research Applications.**

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31-red.svg)](https://streamlit.io/)

## 📌 Project Overview
This project implements a custom **Convolutional Neural Network (CNN)** to classify human emotions in real-time. By leveraging **OpenCV** for facial landmark detection and **TensorFlow** for deep learning inference, the system can identify seven distinct emotions from a live webcam feed.

The project was developed with a focus on **Model Modularity** and **Real-time Pipeline Optimization**, making it suitable for deployment in human-computer interaction (HCI) research.

[Image of CNN architecture for facial expression recognition]

## 🛠️ Technical Implementation

### 1. Model Architecture (Built from Scratch)
Unlike using pre-trained weights, this model was designed specifically for the **FER-2013** dataset constraints (48x48 grayscale images):
- **Feature Extraction**: 4 Convolutional layers with increasing filters (32, 64, 128, 128).
- **Regularization**: Integrated **Batch Normalization** and **Dropout (0.25 to 0.5)** to prevent overfitting.
- **Classification**: A Dense layer of 512 neurons followed by a Softmax output layer for 7 classes.

### 2. The Computer Vision Pipeline
1. **Frame Capture**: Live video stream via OpenCV.
2. **Face Detection**: Utilizes **Haar Cascade Classifiers** for lightweight, low-latency face localization.
3. **Preprocessing**: Frames are converted to grayscale, cropped to the face ROI, and normalized to $[0, 1]$.
4. **Inference**: The processed ROI is fed into the `.h5` model to generate probability distributions.

[Image of real-time face detection and emotion classification workflow]

## 📊 Dataset & Training
- **Dataset**: FER-2013 (Facial Expression Recognition 2013).
- **Optimization**: Adam Optimizer with Categorical Crossentropy loss.
- **Callbacks**: Implemented `EarlyStopping` to monitor validation loss and prevent training stagnation.
- **Data Augmentation**: Used `ImageDataGenerator` for random rotations, zooms, and horizontal flips to improve model robustness.

## 📁 Repository Structure
```text
├── data/                  # FER-2013 Dataset (GitIgnored)
├── models/                # Saved weights (emotion_model.h5)
├── notebooks/             # Jupyter Notebooks for training & EDA
├── app.py                 # Streamlit Real-time Web Application
├── requirements.txt       # Version-pinned dependencies
└── .gitignore             # Optimized for Python/TF environments
