"""Export a Sequential Keras 2 HDF5 checkpoint for TensorFlow.js inference."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def export(checkpoint, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with h5py.File(checkpoint, "r") as model:
        topology = json.loads(model.attrs["model_config"])
        layers = topology["config"]["layers"]
        if (topology["class_name"] != "Sequential"
                or layers[0]["config"]["batch_input_shape"] != [None, 48, 48, 1]
                or layers[-1]["config"]["units"] != 7):
            raise ValueError("Expected a 48×48 grayscale Sequential classifier with 7 outputs")

        weights = []
        with (destination / "weights.bin").open("wb") as out:
            for layer in layers:
                if layer["class_name"] == "InputLayer":
                    continue
                group = model["model_weights"][layer["config"]["name"]]
                for name in group.attrs["weight_names"]:
                    values = np.asarray(group[name], dtype="<f4")
                    if not np.isfinite(values).all():
                        raise ValueError(f"Non-finite weight in {name}")
                    weights.append({"name": name.removesuffix(":0"),
                                    "shape": values.shape, "dtype": "float32"})
                    out.write(values.tobytes())

        manifest = {
            "format": "layers-model",
            "modelTopology": {"model_config": topology},
            "weightsManifest": [{"paths": ["weights.bin"], "weights": weights}],
        }
        (destination / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("web/component/expression"))
    args = parser.parse_args()
    export(args.checkpoint, args.output)
