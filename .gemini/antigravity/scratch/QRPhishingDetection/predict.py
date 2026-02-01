import os
import numpy as np
import tensorflow as tf
import cv2
import sys

# Configuration
MODEL_PATH = "qr_phishing_model.h5"
IMG_SIZE = (128, 128)

def load_and_preprocess_image(image_path):
    """Loads and preprocesses an image for prediction."""
    if not os.path.exists(image_path):
        print(f"Error: File {image_path} not found.")
        return None
    
    try:
        # Load using OpenCV
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)
        img = img / 255.0  # Normalize
        img = np.expand_dims(img, axis=0)  # Add batch dimension
        return img
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

def predict_qr(image_path):
    """Loads the model and predicts the class of the QR image."""
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file {MODEL_PATH} not found. Please run train_model.py first.")
        return
    
    # Load the model
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Preprocess image
    img_array = load_and_preprocess_image(image_path)
    if img_array is None:
        return
    
    # Prediction
    prediction = model.predict(img_array)[0][0]
    
    # Output Requirement: Strictly binary (1 or 0)
    result_class = 1 if prediction > 0.5 else 0
    print(f"\n--- Result ---")
    print(f"Class: {result_class}")
    
    message = "Phished / Malicious" if result_class == 1 else "Not Phished / Benign"
    print(f"Message: {message}")
    print(f"Confidence: {prediction if result_class == 1 else 1 - prediction:.2%}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        predict_qr(img_path)
    else:
        # Example or prompt for input
        path = input("Enter the path to the QR code image for testing: ")
        predict_qr(path)
