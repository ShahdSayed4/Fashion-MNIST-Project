import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from utils.data_utils import load_fashion_mnist_tf, get_class_names
from utils.model_utils import load_model_sklearn, load_model_tf, evaluate_model, evaluate_model_tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import requests
from io import BytesIO

def ensure_directory(directory):
    """Create directory if it doesn't exist"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

def predict_single_image_sklearn(model, image_array, class_names):
    """Predict a single image using scikit-learn model"""
    if image_array.ndim == 1:
        image_array = image_array.reshape(1, -1)
    
    prediction = model.predict(image_array)[0]
    probability = model.predict_proba(image_array)[0]
    
    print(f"Predicted class: {class_names[prediction]} (Class {prediction})")
    print("Class probabilities:")
    for i, prob in enumerate(probability):
        print(f"  {class_names[i]}: {prob:.4f}")
    
    return prediction, probability

def predict_single_image_tf(model, image_array, class_names):
    """Predict a single image using TensorFlow model"""
    if image_array.ndim == 1:
        image_array = image_array.reshape(1, -1)
    
    prediction_proba = model.predict(image_array, verbose=0)
    prediction = np.argmax(prediction_proba, axis=1)[0]
    probabilities = prediction_proba[0]
    
    print(f"Predicted class: {class_names[prediction]} (Class {prediction})")
    print("Class probabilities:")
    for i, prob in enumerate(probabilities):
        print(f"  {class_names[i]}: {prob:.4f}")
    
    return prediction, probabilities

def compare_all_models(models_dict, X_test, y_test, class_names, num_examples=3):
    """Compare predictions from all loaded models"""
    print(f"\nComparing predictions on {num_examples} examples:")
    print("="*70)
    
    indices = np.random.choice(len(X_test), num_examples, replace=False)
    
    for i, idx in enumerate(indices):
        print(f"\nExample {i+1}:")
        print(f"True label: {class_names[y_test[idx]]} (Class {y_test[idx]})")
        
        # Display the image
        image_2d = X_test[idx].reshape(28, 28) if len(X_test[idx].shape) == 1 else X_test[idx]
        plt.figure(figsize=(3, 3))
        plt.imshow(image_2d, cmap='gray')
        plt.title(f"True: {class_names[y_test[idx]]}")
        plt.axis('off')
        plt.show()
        
        # Get predictions from all models
        for model_name, model in models_dict.items():
            print(f"\n{model_name} prediction:")
            if 'tf' in model_name.lower():
                pred, probs = predict_single_image_tf(model, X_test[idx], class_names)
            else:
                pred, probs = predict_single_image_sklearn(model, X_test[idx], class_names)

def predict_custom_image(model, image_path_or_url, class_names, is_tf_model=True):
    """
    Predict a custom image (file path or URL)
    """
    try:
        # Load and preprocess the image
        if image_path_or_url.startswith('http'):
            # Load from URL
            response = requests.get(image_path_or_url)
            image = Image.open(BytesIO(response.content))
        else:
            # Load from file
            image = Image.open(image_path_or_url)
        
        # Convert to grayscale and resize to 28x28
        image = image.convert('L')
        image = image.resize((28, 28))
        
        # Convert to numpy array and normalize
        image_array = np.array(image) / 255.0
        image_flattened = image_array.flatten().reshape(1, -1)
        
        # Make prediction
        if is_tf_model:
            prediction_proba = model.predict(image_flattened, verbose=0)
            prediction = np.argmax(prediction_proba, axis=1)[0]
            probabilities = prediction_proba[0]
        else:
            prediction = model.predict(image_flattened)[0]
            probabilities = model.predict_proba(image_flattened)[0]
        
        # Display the processed image
        plt.figure(figsize=(6, 6))
        plt.imshow(image_array, cmap='gray')
        plt.title(f'Processed Image\nPrediction: {class_names[prediction]}', fontsize=14)
        plt.axis('off')
        
        # Save the figure
        fig_path = 'output/TestPredictions/custom_image_prediction.png'
        ensure_directory(os.path.dirname(fig_path))
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"\nCustom Image Prediction:")
        print(f"Predicted class: {class_names[prediction]} (Class {prediction})")
        print("Class probabilities:")
        for i, prob in enumerate(probabilities):
            print(f"  {class_names[i]}: {prob:.4f}")
        
        return prediction, probabilities, image_array
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return None, None, None

def find_similar_images(model, target_class, X_test, y_test, class_names, num_similar=5, is_tf_model=True):
    """
    Find and display test images that are similar to the target class
    """
    # Get indices of test images that match the target class
    similar_indices = np.where(y_test == target_class)[0]
    
    if len(similar_indices) == 0:
        print(f"No test images found for class: {class_names[target_class]}")
        return
    
    # Select random similar images
    selected_indices = np.random.choice(similar_indices, 
                                      min(num_similar, len(similar_indices)), 
                                      replace=False)
    
    print(f"\nSimilar test images for '{class_names[target_class]}':")
    print("="*50)
    
    # Create figure
    fig, axes = plt.subplots(1, len(selected_indices), figsize=(15, 3))
    if len(selected_indices) == 1:
        axes = [axes]
    
    for i, idx in enumerate(selected_indices):
        # Display image
        image_2d = X_test[idx].reshape(28, 28) if len(X_test[idx].shape) == 1 else X_test[idx]
        axes[i].imshow(image_2d, cmap='gray')
        axes[i].set_title(f'Test Image {i+1}\nTrue: {class_names[y_test[idx]]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    
    # Save the figure
    fig_path = f'output/TestPredictions/similar_{class_names[target_class].lower().replace("/", "_")}.png'
    ensure_directory(os.path.dirname(fig_path))
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return selected_indices

def main():
    # Load data
    (X_train, y_train), (X_test, y_test) = load_fashion_mnist_tf(flatten=True)
    class_names = get_class_names()
    
    models_dict = {}
    
    # Try to load all available models
    try:
        # Load scikit-learn models
        try:
            rf_model = load_model_sklearn('models/fashion_mnist_rf_model.pkl')
            models_dict['Random Forest'] = rf_model
        except Exception as e:
            print(f"Could not load Random Forest model: {e}")
        
        # Load TensorFlow models
        try:
            simple_tf_model = load_model_tf('models/fashion_mnist_simple_tf')
            models_dict['Simple TF Model'] = simple_tf_model
        except Exception as e:
            print(f"Could not load Simple TF model: {e}")
            
        try:
            improved_tf_model = load_model_tf('models/fashion_mnist_improved_tf')
            models_dict['Improved TF Model'] = improved_tf_model
        except Exception as e:
            print(f"Could not load Improved TF model: {e}")
        
        if not models_dict:
            print("No models found! Please run training first.")
            return
        
        # Evaluate each model
        for model_name, model in models_dict.items():
            print(f"\n" + "="*50)
            print(f"EVALUATING {model_name.upper()}")
            print("="*50)
            
            if 'tf' in model_name.lower():
                evaluate_model_tf(model, X_test, y_test, class_names, model_name)
            else:
                evaluate_model(model, X_test, y_test, class_names, model_name)
        
        # Compare predictions
        compare_all_models(models_dict, X_test, y_test, class_names, num_examples=3)
        
        # NEW: Custom image prediction and similar images
        print("\n" + "="*60)
        print("CUSTOM IMAGE PREDICTION AND SIMILAR IMAGES")
        print("="*60)
        
        # Use the best model (Improved TF Model)
        best_model = improved_tf_model if 'Improved TF Model' in models_dict else list(models_dict.values())[0]
        best_model_name = 'Improved TF Model' if 'Improved TF Model' in models_dict else list(models_dict.keys())[0]
        
        print(f"\nUsing {best_model_name} for custom predictions...")
        
        # Example: Predict a shirt and show similar images
        shirt_class = class_names.index('Shirt')
        
        # Find and display similar shirt images from test set
        similar_indices = find_similar_images(best_model, shirt_class, X_test, y_test, class_names, 
                                            num_similar=5, is_tf_model=True)
        
        # Instructions for custom image prediction
        print(f"\nTo predict a custom image:")
        print("1. Save your image in the project folder")
        print("2. Use the test_custom_image.py script")
        print("3. Or call predict_custom_image() function directly")
        
        # Example with a test image (you can replace this with your own image)
        print(f"\nExample prediction on a test shirt image:")
        if similar_indices is not None and len(similar_indices) > 0:
            example_idx = similar_indices[0]
            example_image = X_test[example_idx]
            
            if 'tf' in best_model_name.lower():
                pred, probs = predict_single_image_tf(best_model, example_image, class_names)
            else:
                pred, probs = predict_single_image_sklearn(best_model, example_image, class_names)
            
            # Show the actual image
            plt.figure(figsize=(4, 4))
            image_2d = example_image.reshape(28, 28) if len(example_image.shape) == 1 else example_image
            plt.imshow(image_2d, cmap='gray')
            plt.title(f'Example Test Image\nTrue: Shirt, Pred: {class_names[pred]}')
            plt.axis('off')
            
            # Save the example image
            fig_path = 'output/TestPredictions/example_shirt_prediction.png'
            ensure_directory(os.path.dirname(fig_path))
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            plt.show()
        
    except Exception as e:
        print(f"Error: {e}")
        print("Please run training first to generate models.")

if __name__ == "__main__":
    main()