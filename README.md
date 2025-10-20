# Comment-Sentiment-Analyzer

A machine learning project for sentiment analysis on comments using LightGBM. The model is trained on Reddit data but can be adapted for YouTube or other platforms. It includes a Jupyter notebook for training/evaluation, a FastAPI app for serving predictions, and a test script for model verification.

## Overview
- **Youtube_sentiment.ipynb**: Loads Reddit comment data, preprocesses it (lowercasing, stopword removal, lemmatization), vectorizes with TF-IDF, trains a LightGBM classifier, evaluates performance, and saves the model/vectorizer.
- **app.py**: FastAPI application to load the model and provide endpoints for predicting sentiment on single or batch comments (with optional timestamps).
- **test.py**: Script to verify that the saved model and vectorizer can be loaded without errors.

The model achieves ~81% accuracy on the test set, with balanced performance across classes (positive: 1, neutral: 0, negative: 2).

**Note**: The notebook uses Reddit data from a public GitHub repo, but the project is named for potential YouTube use. To adapt for YouTube, integrate a YouTube API to fetch comments and retrain.

## Prerequisites
- Python 3.8+
- Libraries: `numpy`, `pandas`, `nltk`, `scikit-learn`, `imbalanced-learn`, `lightgbm`, `fastapi`, `uvicorn`, `pydantic`
- NLTK data: stopwords and wordnet (downloaded in the code)
