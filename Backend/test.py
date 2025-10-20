import pickle
import os

# Define paths
model_path = "C:/Users/pc/MLProjects/Youtube_sentiment/lgbm_model.pkl"
vectorizer_path = "C:/Users/pc/MLProjects/Youtube_sentiment/tfidf_vectorizer.pkl"

# Check if files exist
print(f"Model file exists: {os.path.exists(model_path)}")
print(f"Vectorizer file exists: {os.path.exists(vectorizer_path)}")

# Check file sizes
if os.path.exists(model_path):
    print(f"Model file size: {os.path.getsize(model_path)} bytes")
if os.path.exists(vectorizer_path):
    print(f"Vectorizer file size: {os.path.getsize(vectorizer_path)} bytes")

# Test loading model
try:
    with open(model_path, "rb") as file:
        model = pickle.load(file)
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")

# Test loading vectorizer
try:
    with open(vectorizer_path, "rb") as file:
        vectorizer = pickle.load(file)
    print("Vectorizer loaded successfully")
except Exception as e:
    print(f"Error loading vectorizer: {e}")