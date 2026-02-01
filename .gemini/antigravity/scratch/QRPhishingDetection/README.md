# QR Phishing Detection System

This repository contains a CNN-based system to detect malicious QR codes from images.

## Project Structure
- `requirements.txt`: List of required Python libraries.
- `train_model.py`: Script to train the CNN model on the QR code dataset.
- `predict.py`: Script to test a specific QR code image against the trained model.

## How to Run

### 1. Install Dependencies
Run the following command to install the required libraries:
```bash
pip install -r requirements.txt
```

### 2. Train the Model
The dataset is expected to be at `C:\Users\DELL\Downloads\archive`. You can change this path in `train_model.py`.
By default, it uses 25% of the data to speed up training.
```bash
python train_model.py
```
This will:
- Load and preprocess images.
- Train the CNN model.
- Save the model as `qr_phishing_model.h5`.
- Display accuracy, confusion matrix, and classification report.

### 3. Predict / Test an Image
Once the model is trained, you can test it on a new image:
```bash
python predict.py path/to/your/qr_code.png
```
Or simply run:
```bash
python predict.py
```
And follow the prompt to enter the image path.

## Model Output
The system will output:
- **0**: Not Phished / Benign
- **1**: Phished / Malicious
- Human-readable message and confidence score.
