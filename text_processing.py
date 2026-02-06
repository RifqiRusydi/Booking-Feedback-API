import re
from nltk.tokenize import sent_tokenize


def preprocess_feedback(text: str) -> str:
    """
    Fix missing spaces and normalize whitespace
    """
    text = re.sub(r'([.!?])([^\s])', r'\1 \2', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def split_feedback(text: str) -> list:
    """
    Split feedback into short, meaningful units for ML
    """
    text = preprocess_feedback(text)
    sentences = sent_tokenize(text)

    results = []

    for sentence in sentences:
        sentence = sentence.lower()

        # split only on strong contrast words
        parts = re.split(r'\bbut\b|\bhowever\b', sentence)

        for part in parts:
            part = part.strip(" .")
            if len(part.split()) >= 3:  # avoid very short noise
                results.append(part)

    return results
