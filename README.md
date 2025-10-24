# Fashion MNIST Classifier

A comprehensive machine learning project for classifying Fashion MNIST images using both traditional machine learning and deep learning approaches.

## Project Overview

This project implements multiple classifiers for the Fashion MNIST dataset:
- Random Forest (Scikit-learn)
- Neural Networks (TensorFlow/Keras)
- Comparison and evaluation of different models

## Project Structure
Fashion MNIST Project/
├── src/
│ ├── main/
│ │ ├── train.py # Training script for all models
│ │ ├── predict.py # Prediction and evaluation
│ │ └── visualise.py # Data and results visualization
│ └── utils/
│ ├── data_utils.py # Data loading and preprocessing
│ └── model_utils.py # Model saving/loading and evaluation
├── models/ # Trained models (git-ignored)
├── output/ # Output figures and results (git-ignored)
├── requirements.txt
├── run.py # Main entry point
└── README.md