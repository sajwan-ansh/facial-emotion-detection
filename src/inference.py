import numpy as np
import tensorflow as tf

from config import EMOTIONS
from utils import preprocess_face


def load_model(model_path):
    return tf.keras.models.load_model(model_path, compile=False)


def predict_face(model, face):
    probabilities = model.predict(preprocess_face(face), verbose=0)[0]
    probabilities = np.asarray(probabilities, dtype=np.float32)
    total = probabilities.sum()
    if (probabilities.shape != (len(EMOTIONS),)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.isfinite(total) or total <= 0):
        raise ValueError("Model returned invalid expression probabilities")
    return probabilities / total


def prediction_from_probabilities(probabilities, min_confidence=0.45):
    probabilities = np.asarray(probabilities)
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    label = EMOTIONS[index] if confidence >= min_confidence else "Uncertain"
    return label, confidence, index
