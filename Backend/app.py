from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import re
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import uvicorn

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Global variables for model and vectorizer
model = None
vectorizer = None

# Define sentiment mapping
SENTIMENT_MAPPING = {0: "neutral", 1: "positive", 2: "negative"}

# Preprocessing function
def preprocess_comment(comment: str) -> str:
    """Apply preprocessing transformations to a comment."""
    try:
        comment = comment.lower().strip()
        comment = re.sub(r'\n', ' ', comment)
        comment = re.sub(r'[^A-Za-z0-9\s!?.,]', '', comment)
        stop_words = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}
        comment = ' '.join([word for word in comment.split() if word not in stop_words])
        lemmatizer = WordNetLemmatizer()
        return ' '.join([lemmatizer.lemmatize(word) for word in comment.split()])
    except Exception as e:
        print(f"Error in preprocessing comment: {e}")
        return comment

# Model loading function
def load_model(model_path: str, vectorizer_path: str):
    """Load the trained model and vectorizer."""
    try:
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        with open(vectorizer_path, 'rb') as file:
            vectorizer = pickle.load(file)
        return model, vectorizer
    except Exception as e:
        raise Exception(f"Failed to load model or vectorizer: {str(e)}")

# Lifespan handler for startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    global model, vectorizer
    try:
        # Use forward slashes for paths (Windows-compatible)
        model, vectorizer = load_model("C:/Users/pc/MLProjects/Youtube_sentiment/lgbm_model.pkl", "C:/Users/pc/MLProjects/Youtube_sentiment/tfidf_vectorizer.pkl")
        print("Model and vectorizer loaded successfully")
    except Exception as e:
        print(f"Error loading model/vectorizer: {e}")
        raise
    yield
    print("Shutting down application")

# Initialize FastAPI app with lifespan
app = FastAPI(lifespan=lifespan)

# Enable CORS for all routes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define Pydantic models for request validation
class Comment(BaseModel):
    text: str
    timestamp: str = None

class CommentsRequest(BaseModel):
    comments: list[Comment]

class TextsRequest(BaseModel):
    comments: list[str]

# Home route
@app.get("/")
async def home():
    return {"message": "Welcome to our FastAPI app"}

# Prediction route with timestamps
@app.post("/predict_with_timestamps")
async def predict_with_timestamps(request: CommentsRequest):
    """Predict sentiments for comments with timestamps."""
    if not request.comments:
        raise HTTPException(status_code=400, detail="No comments provided")
    try:
        comments = [item.text for item in request.comments]
        timestamps = [item.timestamp for item in request.comments]
        preprocessed_comments = [preprocess_comment(comment) for comment in comments]
        transformed_comments = vectorizer.transform(preprocessed_comments)
        predictions = model.predict(transformed_comments).tolist()
        sentiments = [SENTIMENT_MAPPING[pred] for pred in predictions]
        response = [
            {"comment": comment, "sentiment": sentiment, "timestamp": timestamp}
            for comment, sentiment, timestamp in zip(comments, sentiments, timestamps)
        ]
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# Prediction route without timestamps
@app.post("/predict")
async def predict(request: TextsRequest):
    """Predict sentiments for comments."""
    if not request.comments:
        raise HTTPException(status_code=400, detail="No comments provided")
    try:
        preprocessed_comments = [preprocess_comment(comment) for comment in request.comments]
        transformed_comments = vectorizer.transform(preprocessed_comments)
        predictions = model.predict(transformed_comments).tolist()
        sentiments = [SENTIMENT_MAPPING[pred] for pred in predictions]
        response = [
            {"comment": comment, "sentiment": sentiment}
            for comment, sentiment in zip(request.comments, sentiments)
        ]
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)