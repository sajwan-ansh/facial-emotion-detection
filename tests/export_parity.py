"""Verify predictions from training checkpoints survive export to TF.js."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from model import build_model
from export_web import export


def check(model, inputs, checkpoint_name):
    with TemporaryDirectory() as temp:
        path = Path(temp)
        checkpoint = path / checkpoint_name
        model.save(checkpoint)
        expected = tf.keras.models.load_model(checkpoint, compile=False)(inputs, training=False).numpy()
        export(checkpoint, path / "exported")
        payload = path / "inputs.json"
        payload.write_text(json.dumps({"shape": list(inputs.shape), "values": inputs.ravel().tolist()}))
        result = subprocess.run(
            ["node", str(ROOT / "tests/export_parity.js"), str(path / "exported"), str(payload)],
            check=True, text=True, capture_output=True,
        )
        actual = np.asarray(json.loads(result.stdout))
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
        print(f"{checkpoint_name} → TF.js parity passed, max error {np.max(np.abs(actual-expected)):.8g}")


def main():
    tf.keras.utils.set_random_seed(42)
    inputs = np.random.default_rng(42).uniform(size=(3,48,48,1)).astype(np.float32)
    current = build_model()
    # Update weights and batch-normalization state, not just the initial graph.
    current.train_on_batch(inputs, np.eye(7, dtype=np.float32)[:3])
    check(current, inputs, "trained.keras")

    legacy = tf.keras.Sequential([
        tf.keras.Input(shape=(48,48,1)),
        tf.keras.layers.Conv2D(4, 3, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(7, activation="softmax"),
    ])
    check(legacy, inputs, "legacy.h5")


if __name__ == "__main__":
    main()
