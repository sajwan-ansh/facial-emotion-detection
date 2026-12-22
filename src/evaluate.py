import argparse

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from config import DATA_PATH, EMOTIONS, MODEL_PATH, OUTPUT_DIR
from inference import load_model
from utils import load_fer2013


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=str(MODEL_PATH))
    parser.add_argument("--data_path", default=str(DATA_PATH))
    args = parser.parse_args()
    _, _, (x_test, y_test) = load_fer2013(args.data_path)
    model = load_model(args.model_path)
    probabilities = model.predict(x_test, batch_size=128, verbose=1)
    predictions = np.argmax(probabilities, axis=1)

    labels = list(range(len(EMOTIONS)))
    print(classification_report(y_test, predictions, labels=labels, target_names=EMOTIONS, digits=4, zero_division=0))
    print(f"Accuracy:          {accuracy_score(y_test, predictions):.4f}")
    print(f"Macro F1:          {f1_score(y_test, predictions, average='macro', labels=labels, zero_division=0):.4f}")
    print(f"Weighted F1:       {f1_score(y_test, predictions, average='weighted', labels=labels, zero_division=0):.4f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_test, predictions):.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, predictions, labels=labels, normalize="true")
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Normalized Confusion Matrix")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "confusion_matrix_normalized.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
