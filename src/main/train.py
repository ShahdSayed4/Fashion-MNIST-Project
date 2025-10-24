import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from utils.data_utils import load_fashion_mnist_tf, explore_dataset, get_class_names
from utils.model_utils import save_model_sklearn, save_model_tf
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Scikit-learn models
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

def ensure_directory(directory):
    """Create directory if it doesn't exist"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

# Scikit-learn training functions
def train_random_forest(X_train, y_train):
    """Train Random Forest classifier"""
    print("Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

def train_logistic_regression(X_train, y_train):
    """Train Logistic Regression classifier"""
    print("Training Logistic Regression...")
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

def train_mlp(X_train, y_train):
    """Train Multi-Layer Perceptron"""
    print("Training MLP...")
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=100,
        random_state=42,
        learning_rate_init=0.001
    )
    model.fit(X_train, y_train)
    return model

# TensorFlow training functions
def create_simple_model():
    """Create simple neural network with no hidden layers"""
    print("Creating simple model (no hidden layers)...")
    model = keras.Sequential([
        keras.layers.Dense(10, input_shape=(784,), activation='sigmoid')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def create_improved_model():
    """Create improved neural network with hidden layer"""
    print("Creating improved model (with hidden layer)...")
    model = keras.Sequential([
        keras.layers.Dense(100, input_shape=(784,), activation='relu'),
        keras.layers.Dense(10, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def train_sklearn_models(X_train, y_train):
    """Train all scikit-learn models"""
    print("\n" + "="*50)
    print("TRAINING SCIKIT-LEARN MODELS")
    print("="*50)
    
    models = {}
    
    # Use smaller subset for faster training (remove for full dataset)
    X_train_subset = X_train[:10000]
    y_train_subset = y_train[:10000]
    
    models['random_forest'] = train_random_forest(X_train_subset, y_train_subset)
    # models['logistic_regression'] = train_logistic_regression(X_train_subset, y_train_subset)
    # models['mlp'] = train_mlp(X_train_subset, y_train_subset)
    
    # Save the best scikit-learn model
    save_model_sklearn(models['random_forest'], 'models/fashion_mnist_rf_model.pkl')
    
    return models

def train_tensorflow_models(X_train, y_train, X_test, y_test):
    """Train TensorFlow/Keras models"""
    print("\n" + "="*50)
    print("TRAINING TENSORFLOW MODELS")
    print("="*50)
    
    # Create and train simple model
    simple_model = create_simple_model()
    simple_model.summary()
    
    print("\nTraining simple model...")
    history_simple = simple_model.fit(
        X_train, y_train, 
        epochs=5, 
        validation_data=(X_test, y_test),
        verbose=1,
        batch_size=32
    )
    
    # Create and train improved model
    improved_model = create_improved_model()
    improved_model.summary()
    
    print("\nTraining improved model...")
    history_improved = improved_model.fit(
        X_train, y_train, 
        epochs=5, 
        validation_data=(X_test, y_test),
        verbose=1,
        batch_size=32
    )
    
    # Save models
    save_model_tf(simple_model, 'models/fashion_mnist_simple_tf')
    save_model_tf(improved_model, 'models/fashion_mnist_improved_tf')
    
    return {
        'simple_model': simple_model,
        'improved_model': improved_model,
        'history_simple': history_simple,
        'history_improved': history_improved
    }

def main():
    # Ensure models directory exists
    ensure_directory('models')
    
    # Load data
    print("Loading Fashion MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = load_fashion_mnist_tf(flatten=True)
    class_names = get_class_names()
    
    # Explore dataset
    explore_dataset(X_train, y_train, X_test, y_test)
    
    # Train scikit-learn models
    sklearn_models = train_sklearn_models(X_train, y_train)
    
    # Train TensorFlow models
    tf_models = train_tensorflow_models(X_train, y_train, X_test, y_test)
    
    # Evaluate and compare
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    
    # Evaluate scikit-learn models
    from utils.model_utils import evaluate_model
    for name, model in sklearn_models.items():
        print(f"\nEvaluating {name}...")
        evaluate_model(model, X_test, y_test, class_names)
    
    # Evaluate TensorFlow models
    from utils.model_utils import evaluate_model_tf
    for name in ['simple_model', 'improved_model']:
        print(f"\nEvaluating {name}...")
        evaluate_model_tf(tf_models[name], X_test, y_test, class_names)
    
    print("\nTraining completed! All models saved in 'models/' directory")

if __name__ == "__main__":
    main()