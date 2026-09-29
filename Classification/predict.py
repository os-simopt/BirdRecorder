"""Classify grayscale image crops with a saved Keras weights file."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from models import BUILDERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", choices=BUILDERS, default="seven_conv")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", default=["class_0", "class_1", "class_2", "class_3"],
                        help="Names in the exact target-column order used to train the weights")
    args = parser.parse_args()

    model = BUILDERS[args.model](num_classes=len(args.classes))
    model.load_weights(args.weights)
    for path in args.images:
        with Image.open(path) as image:
            crop = image.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
        sample = np.asarray(crop, dtype="float32")[None, ..., None] / 255
        probabilities = model.predict(sample, verbose=0)[0]
        index = int(np.argmax(probabilities))
        print(f"{path}\t{args.classes[index]}\t{probabilities[index]:.6f}")


if __name__ == "__main__":
    main()
