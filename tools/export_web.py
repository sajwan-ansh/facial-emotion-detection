"""Export this project's Keras 2.15 classifier to TensorFlow.js layers format."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf


def export(checkpoint, destination):
    model = tf.keras.models.load_model(checkpoint, compile=False)
    if (model.input_shape != (None, 48, 48, 1)
            or model.output_shape != (None, 7)
            or model.layers[-1].get_config().get("activation") != "softmax"):
        raise ValueError("Expected a 48×48 grayscale single-input classifier with seven softmax outputs")

    topology = json.loads(model.to_json())
    if topology["class_name"] == "Functional":
        # TF.js Layers uses the legacy Keras graph-model class name.
        topology["class_name"] = "Model"
    if topology["class_name"] not in {"Sequential", "Model"}:
        raise ValueError("Expected a Sequential or Functional Keras model")

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp)
        weights = []
        seen_names = set()
        with (stage / "weights.bin").open("wb") as out:
            for layer in model.layers:
                for variable in layer.weights:
                    name = f"{layer.name}/{variable.name.rsplit('/', 1)[-1].removesuffix(':0')}"
                    values = np.asarray(variable.numpy(), dtype="<f4")
                    if name in seen_names or not np.isfinite(values).all():
                        raise ValueError(f"Duplicate or non-finite weight: {name}")
                    seen_names.add(name)
                    weights.append({"name": name, "shape": list(values.shape), "dtype": "float32"})
                    out.write(values.tobytes())

        manifest = {
            "format": "layers-model",
            "modelTopology": {"model_config": topology},
            "weightsManifest": [{"paths": ["weights.bin"], "weights": weights}],
        }
        (stage / "model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (stage / "weights.bin").replace(destination / "weights.bin")
        (stage / "model.json").replace(destination / "model.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=Path("models/emotion_model.keras"))
    parser.add_argument("--output", type=Path, default=Path("web/component/expression"))
    args = parser.parse_args()
    export(args.checkpoint, args.output)
    print(f"Exported {args.checkpoint} to {args.output}")
