# DeepPhish AI - Multi-Layer Phishing Detection System (User Input + Graphs + Logging)
# ----------------------------------------------------------------------------------
# Features:
# - Uses Kaggle datasets for training URL and email classifiers
# - Simulated OCR for webpage text detection
# - Accepts user input for prediction
# - Displays confusion matrix graphs
# - Logs prediction results to 'prediction_log.csv'

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix
import os

# -------------------------------
# URL Feature Extraction (Layer 1)
# -------------------------------
def extract_url_features(url):
    features = {
        'url_length': len(url),
        'num_dots': url.count('.'),
        'count_at': url.count('@'),
        'count_dash': url.count('-'),
        'count_digits': sum(c.isdigit() for c in url),
        'count_slash': url.count('/'),
        'has_ip': 1 if re.match(r"https?://(?:\d{1,3}\.){3}\d{1,3}(?:[:/]|$)", url) else 0
    }
    match = re.match(r"https?://([^/]+)", url)
    features['hostname_length'] = len(match.group(1)) if match else 0
    return pd.Series(features)

# Load URL Dataset
# New Dataset: PhiUSIIL_Phishing_URL_Dataset.csv
# Columns: 'URL', 'label' (0=Phishing, 1=Legitimate)
dataset_path = "PhishingDetectionSystem/PhiUSIIL_Phishing_URL_Dataset.csv"
if os.path.exists(dataset_path):
    url_df = pd.read_csv(dataset_path)
    # Mapping: 0->1 (Phishing), 1->0 (Legitimate)
    url_df['label'] = url_df['label'].apply(lambda x: 1 if x == 0 else 0)
    
    # Train URL Model
    url_features = url_df['URL'].apply(extract_url_features)
    X_url, X_url_test, y_url, y_url_test = train_test_split(url_features, url_df['label'], test_size=0.2, random_state=42)
    url_model = RandomForestClassifier(n_estimators=100, random_state=42)
    url_model.fit(X_url, y_url)
    
    # Evaluate
    url_pred = url_model.predict(X_url_test)
    print("\n[Layer 1] URL Classifier:\n", classification_report(y_url_test, url_pred))
else:
    print(f"[WARNING] {dataset_path} not found. Skipping Layer 1 training.")
    url_model = None

# -------------------------------
# Email NLP Classifier (Layer 2)
# -------------------------------
# Must contain 'text_combined', 'label'
if os.path.exists("phishing_email.csv"):
    email_df = pd.read_csv("phishing_email.csv")
    email_df = email_df.dropna(subset=['text_combined', 'label'])
    X_email, X_email_test, y_email, y_email_test = train_test_split(email_df['text_combined'], email_df['label'], test_size=0.2, random_state=42)
    email_model = make_pipeline(TfidfVectorizer(), MultinomialNB())
    email_model.fit(X_email, y_email)
    
    # Evaluate
    email_pred = email_model.predict(X_email_test)
    print("\n[Layer 2] Email Classifier:\n", classification_report(y_email_test, email_pred))
else:
    print("[WARNING] phishing_email.csv not found. Skipping Layer 2 training.")
    email_model = None

# -------------------------------
# Webpage Text Classifier (Simulated OCR - Layer 3)
# -------------------------------
def fake_webpage_classification(text):
    phishing_keywords = ["login", "verify", "update", "account", "bank", "reset", "click"]
    score = sum(1 for word in phishing_keywords if word in text.lower())
    return 1 if score >= 2 else 0

# -------------------------------
# DeepPhish AI Multi-Layer Predictor (User Input + Logging)
# -------------------------------
def deepphish_predict(url, email_text, webpage_text):
    # Layer 1
    if url_model:
        url_score = url_model.predict(extract_url_features(url).values.reshape(1, -1))[0]
        url_status = 'Phishing' if url_score else 'Legit'
    else:
        url_score = 0
        url_status = 'Skipped'

    # Layer 2
    if email_model:
        # Note: email_model (Pipeline) handles vectorization internally
        email_score = email_model.predict([email_text])[0]
        email_status = 'Phishing' if email_score else 'Legit'
    else:
        email_score = 0
        email_status = 'Skipped'

    # Layer 3
    webpage_score = fake_webpage_classification(webpage_text)
    webpage_status = 'Phishing' if webpage_score else 'Legit'

    # Final logic (simple average if all present, else fallback)
    components = []
    if url_model: components.append(url_score)
    if email_model: components.append(email_score)
    components.append(webpage_score)
    
    final_score = sum(components) / len(components) if components else 0
    verdict = "Phishing" if final_score >= 0.5 else "Legitimate"

    print("\n==== DEEPPHISH AI PREDICTION ====")
    print(f"URL Score      : {url_score} ({url_status})")
    print(f"Email Score    : {email_score} ({email_status})")
    print(f"Webpage Score  : {webpage_score} ({webpage_status})")
    print(f"Final Verdict  : {verdict}")

    log_entry = pd.DataFrame([{
        'URL': url,
        'Email Text': email_text,
        'Webpage Text': webpage_text,
        'URL Score': url_score,
        'Email Score': email_score,
        'Webpage Score': webpage_score,
        'Final Verdict': verdict
    }])
    
    log_file = "prediction_log.csv"
    if os.path.exists(log_file):
        log_entry.to_csv(log_file, mode='a', header=False, index=False)
    else:
        log_entry.to_csv(log_file, index=False)

    return {
        "url_score": url_score,
        "email_score": email_score,
        "webpage_score": webpage_score,
        "final_prediction": verdict
    }

# -------------------------------
# User Input and Prediction
# -------------------------------
if __name__ == "__main__":
    if not os.path.exists("PhishingDetectionSystem/PhiUSIIL_Phishing_URL_Dataset.csv") or not os.path.exists("phishing_email.csv"):
        print("\n[!] DATASETS MISSING: The Kaggle datasets are missing.")
        print("    Code will run with mocked logic for demonstration where models are unavailable.\n")

    print("\nEnter inputs for phishing detection:")
    try:
        url_input = input("Enter suspicious URL: ")
        email_input = input("Enter email text: ")
        webpage_input = input("Enter webpage visible text: ")
        
        result = deepphish_predict(url_input, email_input, webpage_input)
        print("\nFinal Prediction Output:", result)
    except EOFError:
        print("\n[Error] No input provided.")
