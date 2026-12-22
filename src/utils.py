"""Dataset loading and face preprocessing helpers."""

import cv2
import numpy as np
import pandas as pd

from config import DATA_PATH, EMOTIONS, IMG_SIZE, NUM_CLASSES


def load_fer2013(csv_path=DATA_PATH):
    """Load FER-2013 into train, validation and test numpy arrays."""
    df = pd.read_csv(csv_path)
    required = {"emotion", "pixels", "Usage"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"FER-2013 CSV is missing columns: {sorted(missing)}")

    splits = {}
    for usage, split_name in {
        "Training": "train",
        "PublicTest": "validation",
        "PrivateTest": "test",
    }.items():
        subset = df[df["Usage"] == usage]
        if subset.empty:
            raise ValueError(f"FER-2013 split '{usage}' is empty")

        pixels = np.stack([
            np.asarray(str(value).split(), dtype=np.float32) for value in subset["pixels"]
        ])
        if pixels.shape[1] != IMG_SIZE * IMG_SIZE:
            raise ValueError("Unexpected FER-2013 image size")
        if not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels > 255)):
            raise ValueError("FER-2013 pixels must be finite and in [0, 255]")

        images = pixels.reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
        raw_labels = subset["emotion"].to_numpy(dtype=np.float64)
        if (not np.isfinite(raw_labels).all()
                or np.any(raw_labels != np.floor(raw_labels))
                or np.any((raw_labels < 0) | (raw_labels >= NUM_CLASSES))):
            raise ValueError("Emotion labels must be integers in the supported 0-6 range")
        labels = raw_labels.astype(np.int64)
        splits[split_name] = (images, labels)

    return splits["train"], splits["validation"], splits["test"]


def preprocess_face(face):
    """Resize a grayscale face crop without repeating/truncating pixels."""
    face = np.asarray(face)
    if face.ndim != 2:
        raise ValueError(f"Expected a grayscale 2-D face crop, got shape {face.shape}")
    if face.size == 0:
        raise ValueError("Face crop must not be empty")

    # Integer camera pixels always use [0, 255], even for an all-dark crop.
    # Floating-point inputs must already be normalized to [0, 1].
    if np.issubdtype(face.dtype, np.integer):
        limit = 255
    elif np.issubdtype(face.dtype, np.floating):
        limit = 1
    else:
        raise ValueError("Expected integer pixels or normalized floating-point pixels")
    if not np.isfinite(face).all() or np.any((face < 0) | (face > limit)):
        raise ValueError(f"Face pixels must be finite and in [0, {limit}]")

    face = face.astype(np.float32) / limit
    # OpenCV linear resize matches the browser's half-pixel bilinear convention.
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return face.reshape(1, IMG_SIZE, IMG_SIZE, 1)


def emotion_name(index):
    return EMOTIONS[int(index)]
