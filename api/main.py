from fastapi import FastAPI
import pickle
import re

def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

app = FastAPI()

# Load model
model = pickle.load(open("../model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("../model/vectorizer.pkl", "rb"))

# @app.post("/predict")
# def predict(data: dict):
#     msg = data["message"]

#     vec = vectorizer.transform([msg])
#     result = model.predict(vec)[0]

#     return {
#         "message": msg,
#         "prediction": "Spam 🚨" if result == 1 else "Not Spam ✅"
#     }

@app.post("/predict")
def predict(data: dict):
    msg = data["message"]

    # ✅ clean the text
    msg = clean(msg)

    # ✅ vectorize
    vec = vectorizer.transform([msg])

    # ✅ get probability instead of direct prediction
    proba = model.predict_proba(vec)[0][1]

    # ✅ apply threshold
    if proba > 0.7:
        result = "Spam 🚨"
    else:
        result = "Ham ✅"

    return {
        "message": msg,
        "prediction": result,
        "confidence": float(proba)
    }