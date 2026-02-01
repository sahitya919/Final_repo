import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import random

# Configuration
DATASET_PATH = r"C:\Users\DELL\Downloads\archive"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SAMPLE_PERCENTAGE = 0.25 # Use 25% of data as requested
EPOCHS = 10
MODEL_SAVE_PATH = "qr_phishing_model.h5"

def load_data_subset(base_path, sample_pct):
    """Loads a subset of image paths and labels."""
    categories = ['benign', 'malicious']
    all_paths = []
    all_labels = []
    
    for label, category in enumerate(categories):
        cat_path = os.path.join(base_path, category)
        paths = glob.glob(os.path.join(cat_path, "*.*"))
        # Sample the data
        sample_size = int(len(paths) * sample_pct)
        sampled_paths = random.sample(paths, sample_size)
        
        all_paths.extend(sampled_paths)
        all_labels.extend([label] * sample_size)
    
    return all_paths, all_labels

def preprocess_image(path, label):
    """Reads and normalizes an image."""
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = img / 255.0  # Normalization
    return img, label

def create_dataset(paths, labels, training=True):
    """Creates a high-performance tf.data pipeline."""
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.shuffle(buffer_size=len(paths))
    dataset = dataset.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    if training:
        # Data Augmentation (Simplified for CNN layer or using map)
        pass # Better applied as layers in the model for efficiency
        
    dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return dataset

def build_model():
    """Defines the CNN architecture."""
    model = models.Sequential([
        # Data Augmentation Layers
        layers.RandomRotation(0.1, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.RandomZoom(0.1),
        layers.RandomFlip("horizontal"),
        
        # CNN Layers
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dropout(0.5), # Prevent overfitting
        layers.Dense(128, activation='relu'),
        layers.Dense(1, activation='sigmoid') # Binary classification
    ])
    
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    print(f"Loading {SAMPLE_PERCENTAGE*100}% of the dataset...")
    paths, labels = load_data_subset(DATASET_PATH, SAMPLE_PERCENTAGE)
    
    # Split into Train, Val, Test (70, 15, 15)
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        paths, labels, test_size=0.3, random_state=42, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        test_paths, test_labels, test_size=0.5, random_state=42, stratify=test_labels
    )
    
    print(f"Total samples: {len(paths)}")
    print(f"Train samples: {len(train_paths)}")
    print(f"Val samples: {len(val_paths)}")
    print(f"Test samples: {len(test_paths)}")
    
    train_ds = create_dataset(train_paths, train_labels)
    val_ds = create_dataset(val_paths, val_labels, training=False)
    test_ds = create_dataset(test_paths, test_labels, training=False)
    
    model = build_model()
    model.summary()
    
    # Training
    print("Starting training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )
    
    # Save Model
    model.save(MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")
    
    # Visualizing Accuracy
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()
    plt.show()
    
    # Evaluation
    print("\nEvaluating on Test Set:")
    y_true = []
    y_pred = []
    
    for imgs, lbls in test_ds:
        preds = model.predict(imgs)
        y_true.extend(lbls.numpy())
        y_pred.extend((preds > 0.5).astype(int).flatten())
        
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Benign', 'Malicious']))
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign', 'Malicious'], yticklabels=['Benign', 'Malicious'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()

if __name__ == "__main__":
    main()
