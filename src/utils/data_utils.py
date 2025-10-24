import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def load_fashion_mnist_tf(flatten=True):
    """
    Load Fashion MNIST dataset using TensorFlow
    Returns flattened arrays by default
    """
    (X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()
    
    # Normalize pixel values
    X_train = X_train / 255.0
    X_test = X_test / 255.0
    
    if flatten:
        # Flatten 28x28 images to 784-dimensional vectors
        X_train = X_train.reshape(len(X_train), 28*28)
        X_test = X_test.reshape(len(X_test), 28*28)
    
    return (X_train, y_train), (X_test, y_test)

def get_class_names():
    """
    Return Fashion MNIST class names
    """
    return [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]

def explore_dataset(X_train, y_train, X_test, y_test):
    """
    Explore dataset characteristics
    """
    print("Dataset Exploration:")
    print(f"Training set: {X_train.shape} images, {y_train.shape} labels")
    print(f"Test set: {X_test.shape} images, {y_test.shape} labels")
    print(f"Feature dimension: {X_train.shape[1]}")
    print(f"Number of classes: {len(np.unique(y_train))}")
    print(f"Class distribution: {np.bincount(y_train)}")

def visualize_samples(X, y, class_names, num_samples=10, flatten=True):
    """Visualize random samples from the dataset"""
    plt.figure(figsize=(12, 6))
    
    indices = np.random.choice(len(X), num_samples, replace=False)
    
    for i, idx in enumerate(indices):
        plt.subplot(2, 5, i + 1)
        
        # Reshape flattened image back to 28x28 for display if needed
        if flatten and len(X[idx].shape) == 1:
            image = X[idx].reshape(28, 28)
        else:
            image = X[idx]
            
        plt.imshow(image, cmap='gray')
        plt.title(f'{class_names[y[idx]]} (Class {y[idx]})')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    return plt

def plot_class_examples(X, y, class_names, samples_per_class=5):
    """Plot multiple examples for each class"""
    num_classes = len(class_names)
    plt.figure(figsize=(15, 12))
    
    for class_idx in range(num_classes):
        # Find indices for this class
        class_indices = np.where(y == class_idx)[0]
        
        # Select random samples
        selected_indices = np.random.choice(class_indices, 
                                          min(samples_per_class, len(class_indices)), 
                                          replace=False)
        
        for i, idx in enumerate(selected_indices):
            plt.subplot(num_classes, samples_per_class, 
                       class_idx * samples_per_class + i + 1)
            
            # Reshape if flattened
            if len(X[idx].shape) == 1:
                img = X[idx].reshape(28, 28)
            else:
                img = X[idx]
                
            plt.imshow(img, cmap='gray')
            
            # Only show class name for first image in row
            if i == 0:
                plt.ylabel(class_names[class_idx], rotation=0, ha='right')
            
            plt.axis('off')
    
    plt.suptitle('Fashion MNIST - Examples for Each Class', fontsize=16, y=0.95)
    plt.tight_layout()
    plt.show()
    return plt