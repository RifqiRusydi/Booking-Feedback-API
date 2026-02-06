# booking_feedback_api.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
from typing import List, Dict
import os
import nltk

from text_processing import preprocess_feedback, split_feedback



# ---------------------------
# NLTK setup for Render
# ---------------------------
NLTK_DATA_DIR = "/opt/render/nltk_data"
os.makedirs(NLTK_DATA_DIR, exist_ok=True)

nltk.data.path.append(NLTK_DATA_DIR)

for resource in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, download_dir=NLTK_DATA_DIR)


# ---------------------------
# Load trained models
# ---------------------------
intent_model = joblib.load("intent_clf.pkl")
dept_model = joblib.load("dept_clf.pkl")

# ---------------------------
# FastAPI app
# ---------------------------
app = FastAPI(
    title="Booking Feedback Classifier API",
    description="Classifies feedback into Intent and Department at sentence-level with probabilities",
    version="1.0.0"
)

# ---------------------------
# Request & Response Models
# ---------------------------
class FeedbackInput(BaseModel):
    feedback: str


class SentenceClassification(BaseModel):
    FeedbackText: str
    Intent: str
    IntentProb: float
    Department: str
    DepartmentProb: float


class ClassificationResponse(BaseModel):
    results: List[SentenceClassification]

# ---------------------------
# Utility function
# ---------------------------
def classify_sentences(sentences: List[str]) -> List[Dict]:
    """
    Predict Intent and Department for a list of sentences
    """
    # Batch prediction
    intent_preds = intent_model.predict(sentences)
    dept_preds = dept_model.predict(sentences)

    # Probabilities
    intent_probs = intent_model.predict_proba(sentences)
    dept_probs = dept_model.predict_proba(sentences)

    results = []
    for i, s in enumerate(sentences):
        intent_label = intent_preds[i]
        dept_label = dept_preds[i]

        # Max probability for each prediction
        intent_conf = max(intent_probs[i])
        dept_conf = max(dept_probs[i])

        results.append({
            "FeedbackText": s,
            "Intent": intent_label,
            "IntentProb": round(float(intent_conf), 3),
            "Department": dept_label,
            "DepartmentProb": round(float(dept_conf), 3)
        })

    return results

# ---------------------------
# API Endpoint
# ---------------------------
@app.post("/classify", response_model=ClassificationResponse)
def classify_feedback(input: FeedbackInput):
    feedback = input.feedback.strip()
    if not feedback:
        raise HTTPException(status_code=400, detail="Feedback is empty")

    # Preprocess and split
    clean_text = preprocess_feedback(feedback)
    sentences = split_feedback(clean_text)

    if not sentences:
        raise HTTPException(status_code=400, detail="No valid sentences to classify")

    results = classify_sentences(sentences)
    return {"results": results}

# ---------------------------
# Run the API
# ---------------------------
# To run: uvicorn booking_feedback_api:app --reload

