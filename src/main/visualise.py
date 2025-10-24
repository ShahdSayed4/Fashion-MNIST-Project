import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils.data_utils import load_fashion_mnist_tf, get_class_names, visualize_samples
from utils.model_utils import load_model_tf, load_model_sklearn
import tensorflow as tf
from sklearn.metrics import confusion_matrix
import pandas as pd

def plot_dataset_distribution(y_train, y_test, class_names):
    """Plot class distribution in train and test sets"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Train distribution
    train_counts = np.bincount(y_train)
    ax1.bar(range(len(class_names)), train_counts, color='skyblue', alpha=0.7)
    ax1.set_title('Training Set Class Distribution')
    ax1.set_xlabel('Class')
    ax1.set_ylabel('Number of Samples')
    ax1.set_xticks(range(len(class_names)))
    ax1.set_xticklabels(class_names, rotation=45)
    
    # Add value labels on bars
    for i, count in enumerate(train_counts):
        ax1.text(i, count + 50, str(count), ha='center', va='bottom')
    
    # Test distribution
    test_counts = np.bincount(y_test)
    ax2.bar(range(len(class_names)), test_counts, color='lightcoral', alpha=0.7)
    ax2.set_title('Test Set Class Distribution')
    ax2.set_xlabel('Class')
    ax2.set_ylabel('Number of Samples')
    ax2.set_xticks(range(len(class_names)))
    ax2.set_xticklabels(class_names, rotation=45)
    
    # Add value labels on bars
    for i, count in enumerate(test_counts):
        ax2.text(i, count + 10, str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

def plot_sample_images_grid(X, y, class_names, num_samples=20):
    """Plot a grid of sample images"""
    plt.figure(figsize=(12, 10))
    
    # Calculate grid dimensions
    rows = int(np.sqrt(num_samples))
    cols = int(np.ceil(num_samples / rows))
    
    for i in range(num_samples):
        plt.subplot(rows, cols, i + 1)
        
        # Reshape if flattened
        if len(X[i].shape) == 1:
            img = X[i].reshape(28, 28)
        else:
            img = X[i]
            
        plt.imshow(img, cmap='gray')
        plt.title(f'{class_names[y[i]]}', fontsize=8)
        plt.axis('off')
    
    plt.suptitle('Fashion MNIST Sample Images', fontsize=16, y=0.95)
    plt.tight_layout()
    plt.show()

def plot_pixel_intensity_distribution(X_train, X_test):
    """Plot distribution of pixel intensities"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Flatten all images for histogram
    train_pixels = X_train.flatten()
    test_pixels = X_test.flatten()
    
    ax1.hist(train_pixels, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax1.set_title('Training Set Pixel Intensity Distribution')
    ax1.set_xlabel('Pixel Intensity')
    ax1.set_ylabel('Frequency')
    ax1.grid(True, alpha=0.3)
    
    ax2.hist(test_pixels, bins=50, alpha=0.7, color='red', edgecolor='black')
    ax2.set_title('Test Set Pixel Intensity Distribution')
    ax2.set_xlabel('Pixel Intensity')
    ax2.set_ylabel('Frequency')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_model_predictions_comparison(models_dict, X_test, y_test, class_names, num_examples=10):
    """Compare predictions from multiple models"""
    # Select random examples
    indices = np.random.choice(len(X_test), num_examples, replace=False)
    
    # Calculate grid size
    rows = num_examples
    cols = len(models_dict) + 1  # +1 for true label
    
    plt.figure(figsize=(4 * cols, 4 * rows))
    
    for i, idx in enumerate(indices):
        # Plot original image
        plt.subplot(rows, cols, i * cols + 1)
        
        # Reshape if flattened
        if len(X_test[idx].shape) == 1:
            img = X_test[idx].reshape(28, 28)
        else:
            img = X_test[idx]
            
        plt.imshow(img, cmap='gray')
        plt.title(f'True: {class_names[y_test[idx]]}', fontsize=10, color='green')
        plt.axis('off')
        
        # Plot predictions from each model
        for j, (model_name, model) in enumerate(models_dict.items()):
            plt.subplot(rows, cols, i * cols + j + 2)
            
            # Make prediction
            if hasattr(model, 'predict'):  # TensorFlow model
                pred_proba = model.predict(X_test[idx:idx+1], verbose=0)
                pred_class = np.argmax(pred_proba, axis=1)[0]
                confidence = np.max(pred_proba)
            else:  # scikit-learn model
                pred_proba = model.predict_proba(X_test[idx:idx+1])
                pred_class = model.predict(X_test[idx:idx+1])[0]
                confidence = np.max(pred_proba)
            
            # Plot image with prediction
            plt.imshow(img, cmap='gray')
            color = 'green' if pred_class == y_test[idx] else 'red'
            plt.title(f'{model_name}\nPred: {class_names[pred_class]}\nConf: {confidence:.3f}', 
                     fontsize=8, color=color)
            plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix_comparison(models_dict, X_test, y_test, class_names):
    """Plot confusion matrices for multiple models side by side"""
    num_models = len(models_dict)
    fig, axes = plt.subplots(1, num_models, figsize=(6 * num_models, 5))
    
    if num_models == 1:
        axes = [axes]
    
    for ax, (model_name, model) in zip(axes, models_dict.items()):
        # Get predictions
        if hasattr(model, 'predict'):  # TensorFlow model
            y_pred_proba = model.predict(X_test, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
        else:  # scikit-learn model
            y_pred = model.predict(X_test)
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Plot confusion matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=class_names, yticklabels=class_names)
        ax.set_title(f'Confusion Matrix - {model_name}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.tick_params(axis='x', rotation=45)
        ax.tick_params(axis='y', rotation=0)
    
    plt.tight_layout()
    plt.show()

def plot_feature_importance_heatmap(model, class_names, num_features=100):
    """Plot heatmap of feature importance (for the first layer)"""
    if hasattr(model, 'layers'):
        # For TensorFlow models, get weights from first layer
        weights = model.layers[0].get_weights()[0]  # Weight matrix
        
        plt.figure(figsize=(12, 8))
        
        # Plot weight matrix as heatmap
        sns.heatmap(weights.T, cmap='RdBu_r', center=0,
                   xticklabels=False, yticklabels=class_names)
        plt.title('First Layer Weight Matrix Heatmap\n(Rows: Input pixels, Columns: Output classes)')
        plt.xlabel('Input Features (Pixels)')
        plt.ylabel('Output Classes')
        plt.tight_layout()
        plt.show()
        
    elif hasattr(model, 'feature_importances_'):
        # For scikit-learn models with feature importance
        importances = model.feature_importances_
        
        # Reshape to 28x28 for visualization
        importance_map = importances.reshape(28, 28)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(importance_map, cmap='hot', cbar_kws={'label': 'Feature Importance'})
        plt.title('Feature Importance Heatmap (Random Forest)')
        plt.xlabel('X Pixel')
        plt.ylabel('Y Pixel')
        plt.tight_layout()
        plt.show()

def plot_misclassified_examples(model, X_test, y_test, class_names, num_examples=10):
    """Plot examples that the model misclassified"""
    # Get predictions
    if hasattr(model, 'predict'):
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
    else:
        y_pred = model.predict(X_test)
    
    # Find misclassified examples
    misclassified_idx = np.where(y_pred != y_test)[0]
    
    if len(misclassified_idx) == 0:
        print("No misclassified examples found!")
        return
    
    # Select random misclassified examples
    selected_idx = np.random.choice(misclassified_idx, 
                                   min(num_examples, len(misclassified_idx)), 
                                   replace=False)
    
    # Calculate grid size
    rows = int(np.ceil(len(selected_idx) / 5))
    cols = min(5, len(selected_idx))
    
    plt.figure(figsize=(15, 3 * rows))
    
    for i, idx in enumerate(selected_idx):
        plt.subplot(rows, cols, i + 1)
        
        # Reshape if flattened
        if len(X_test[idx].shape) == 1:
            img = X_test[idx].reshape(28, 28)
        else:
            img = X_test[idx]
            
        plt.imshow(img, cmap='gray')
        
        # Get confidence if available
        confidence = ""
        if hasattr(model, 'predict'):
            pred_proba = model.predict(X_test[idx:idx+1], verbose=0)
            confidence = f"\nConf: {np.max(pred_proba):.3f}"
        
        plt.title(f'True: {class_names[y_test[idx]]}\nPred: {class_names[y_pred[idx]]}{confidence}', 
                 fontsize=10, color='red')
        plt.axis('off')
    
    plt.suptitle('Misclassified Examples', fontsize=16, y=0.95)
    plt.tight_layout()
    plt.show()
    
    # Print misclassification statistics
    accuracy = np.mean(y_pred == y_test)
    print(f"Model Accuracy: {accuracy:.4f}")
    print(f"Number of misclassified examples: {len(misclassified_idx)}/{len(y_test)}")
    print(f"Misclassification rate: {len(misclassified_idx)/len(y_test):.4f}")

def plot_training_history_comparison(histories_dict):
    """Compare training histories of multiple models"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    for model_name, history in histories_dict.items():
        # Plot accuracy
        if 'accuracy' in history.history:
            ax1.plot(history.history['accuracy'], label=f'{model_name} Train', linewidth=2)
            if 'val_accuracy' in history.history:
                ax1.plot(history.history['val_accuracy'], '--', label=f'{model_name} Val', linewidth=2)
        
        # Plot loss
        if 'loss' in history.history:
            ax2.plot(history.history['loss'], label=f'{model_name} Train', linewidth=2)
            if 'val_loss' in history.history:
                ax2.plot(history.history['val_loss'], '--', label=f'{model_name} Val', linewidth=2)
    
    ax1.set_title('Model Accuracy Comparison')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.set_title('Model Loss Comparison')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    """Main visualization function"""
    print("Loading Fashion MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = load_fashion_mnist_tf(flatten=True)
    class_names = get_class_names()
    
    print("\n" + "="*60)
    print("FASHION MNIST DATASET VISUALIZATION")
    print("="*60)
    
    # 1. Basic dataset visualization
    print("\n1. Dataset Overview and Distribution")
    plot_dataset_distribution(y_train, y_test, class_names)
    
    # 2. Sample images
    print("\n2. Sample Images from Dataset")
    plot_sample_images_grid(X_train, y_train, class_names, num_samples=20)
    
    # 3. Pixel intensity distribution
    print("\n3. Pixel Intensity Distribution")
    plot_pixel_intensity_distribution(X_train, X_test)
    
    # 4. Individual samples with class names
    print("\n4. Random Samples with Labels")
    visualize_samples(X_train, y_train, class_names, num_samples=10)
    
    # Try to load models for advanced visualizations
    try:
        print("\n" + "="*60)
        print("MODEL-BASED VISUALIZATIONS")
        print("="*60)
        
        models_dict = {}
        
        # Try to load TensorFlow models
        try:
            simple_model = load_model_tf('models/fashion_mnist_simple_tf')
            improved_model = load_model_tf('models/fashion_mnist_improved_tf')
            models_dict['Simple TF'] = simple_model
            models_dict['Improved TF'] = improved_model
        except:
            print("TensorFlow models not found. Skipping model-based visualizations.")
            print("Run 'python run.py --mode train' to train TensorFlow models first.")
            return
        
        # 5. Model predictions comparison
        print("\n5. Model Predictions Comparison")
        plot_model_predictions_comparison(models_dict, X_test, y_test, class_names, num_examples=5)
        
        # 6. Confusion matrix comparison
        print("\n6. Confusion Matrix Comparison")
        plot_confusion_matrix_comparison(models_dict, X_test, y_test, class_names)
        
        # 7. Feature importance (for first model)
        print("\n7. Feature Importance Heatmap")
        first_model_name = list(models_dict.keys())[0]
        first_model = models_dict[first_model_name]
        plot_feature_importance_heatmap(first_model, class_names)
        
        # 8. Misclassified examples (for improved model)
        print("\n8. Misclassified Examples Analysis")
        plot_misclassified_examples(improved_model, X_test, y_test, class_names, num_examples=12)
        
    except Exception as e:
        print(f"Error in model-based visualizations: {e}")
        print("Some visualizations require trained models. Please train models first.")

if __name__ == "__main__":
    main()