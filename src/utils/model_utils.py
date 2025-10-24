import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

def ensure_directory(directory):
    """Create directory if it doesn't exist"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

# TensorFlow model functions
def save_model_tf(model, filename):
    """Save TensorFlow model with proper extension"""
    if not filename.endswith('.keras'):
        filename += '.keras'
    
    ensure_directory(os.path.dirname(filename))
    model.save(filename)
    print(f"TensorFlow model saved as {filename}")

def load_model_tf(filename):
    """Load TensorFlow model"""
    if not filename.endswith('.keras'):
        filename += '.keras'
    
    model = tf.keras.models.load_model(filename)
    print(f"TensorFlow model loaded from {filename}")
    return model

# Scikit-learn model functions
def save_model_sklearn(model, filename):
    """Save scikit-learn model"""
    ensure_directory(os.path.dirname(filename))
    joblib.dump(model, filename)
    print(f"Scikit-learn model saved as {filename}")

def load_model_sklearn(filename):
    """Load scikit-learn model"""
    model = joblib.load(filename)
    print(f"Scikit-learn model loaded from {filename}")
    return model

# Evaluation functions for both
def evaluate_model_tf(model, X_test, y_test, class_names, model_name="Model"):
    """Evaluate TensorFlow model and save figures"""
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    print("Model Evaluation:")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Save confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 8})
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, pad=20)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save the figure
    fig_path = f'output/Figures/confusion_matrix_{model_name.lower().replace(" ", "_")}.png'
    ensure_directory(os.path.dirname(fig_path))
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    return y_pred, test_accuracy

def evaluate_model(model, X_test, y_test, class_names, model_name="Model"):
    """Evaluate scikit-learn model and save figures"""
    y_pred = model.predict(X_test)
    
    print("Model Evaluation:")
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Save confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 8})
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, pad=20)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save the figure
    fig_path = f'output/Figures/confusion_matrix_{model_name.lower().replace(" ", "_")}.png'
    ensure_directory(os.path.dirname(fig_path))
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    return y_pred, accuracy

def plot_training_history(history, model_name="Model"):
    """Plot training history for TensorFlow models and save figures"""
    plt.figure(figsize=(15, 6))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label=f'{model_name} Train Accuracy', linewidth=2)
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], '--', label=f'{model_name} Val Accuracy', linewidth=2)
    plt.title(f'{model_name} - Accuracy', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label=f'{model_name} Train Loss', linewidth=2)
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], '--', label=f'{model_name} Val Loss', linewidth=2)
    plt.title(f'{model_name} - Loss', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the figure
    fig_path = f'output/Figures/training_history_{model_name.lower().replace(" ", "_")}.png'
    ensure_directory(os.path.dirname(fig_path))
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    return plt