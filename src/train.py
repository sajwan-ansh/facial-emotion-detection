import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from config import DATA_PATH, MODEL_PATH, NUM_CLASSES, OUTPUT_DIR
from model import build_model
from utils import load_fer2013


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_path", default=str(DATA_PATH))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--sample_size", type=int, default=None)
    parser.add_argument("--model_path", default=str(MODEL_PATH))
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or (args.sample_size is not None and args.sample_size < 1):
        parser.error("epochs, batch_size and sample_size must be positive")
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_val, y_val), _ = load_fer2013(args.data_path)
    if args.sample_size is not None:
        n = min(args.sample_size, len(x_train))
        indices = np.random.default_rng(args.seed).choice(len(x_train), n, replace=False)
        x_train, y_train = x_train[indices], y_train[indices]

    y_train_oh = tf.keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_val_oh = tf.keras.utils.to_categorical(y_val, NUM_CLASSES)
    classes = np.unique(y_train)
    if len(classes) != NUM_CLASSES:
        raise ValueError("Training selection omits one or more expression classes; increase sample_size")
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes.tolist(), weights.tolist()))

    augmentation = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=12, width_shift_range=0.10, height_shift_range=0.10,
        zoom_range=0.12, shear_range=0.08, horizontal_flip=True, fill_mode="reflect"
    )
    model = build_model()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(args.model_path, monitor="val_loss", mode="min", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]
    history = model.fit(
        augmentation.flow(x_train, y_train_oh, batch_size=args.batch_size, seed=args.seed),
        validation_data=(x_val, y_val_oh), epochs=args.epochs,
        class_weight=class_weights, callbacks=callbacks,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="validation")
    axes[0].set_title("Accuracy"); axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="validation")
    axes[1].set_title("Loss"); axes[1].legend()
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=150); plt.close(fig)
    print(f"Best model saved to {args.model_path}")
    print("Class weights:", class_weights)
    print("Training seed:", args.seed)


if __name__ == "__main__":
    main()
