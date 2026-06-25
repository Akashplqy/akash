"""
train_model.py
----------------
Trains a simple intent-classification model for the Voice Assistant.

Pipeline:
    raw text  ->  TF-IDF vectorizer  ->  Logistic Regression classifier  ->  intent tag

Run:
    python model/train_model.py
"""

import json
import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INTENTS_PATH = os.path.join(BASE_DIR, "data", "intents.json")
MODEL_PATH = os.path.join(BASE_DIR, "model", "chatbot_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "vectorizer.pkl")


def load_training_data(intents_path):
    """Flatten intents.json into (pattern, tag) pairs."""
    with open(intents_path, "r", encoding="utf-8") as f:
        intents = json.load(f)["intents"]

    texts, labels = [], []
    for intent in intents:
        tag = intent["tag"]
        for pattern in intent["patterns"]:
            texts.append(pattern.lower())
            labels.append(tag)
    return texts, labels


def train():
    print("Loading training data...")
    texts, labels = load_training_data(INTENTS_PATH)
    print(f"Loaded {len(texts)} training examples across {len(set(labels))} intents.")

    # Vectorize text
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)
    y = labels

    # Split for a quick sanity check on accuracy (dataset is small, so this is illustrative)
    if len(set(labels)) > 1 and len(texts) >= 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = X, X, y, y

    print("Training classifier...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Validation accuracy: {acc * 100:.2f}%")

    # Retrain on full dataset for best final performance
    model.fit(X, y)

    # Save artifacts
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved vectorizer to: {VECTORIZER_PATH}")


if __name__ == "__main__":
    train()
