"""Train a grayscale crop classifier from four NumPy arrays.

Example: python Classification/train.py --data Classification/data --model seven_conv
"""

import argparse
from pathlib import Path

import numpy as np

from models import BUILDERS


FILES = {
    "train_images": "bird_classification_train_data.npy",
    "train_targets": "bird_classification_train_targets.npy",
    "val_images": "bird_classification_val_data.npy",
    "val_targets": "bird_classification_val_targets.npy",
}


def load_data(folder):
    arrays = {key: np.load(folder / name) for key, name in FILES.items()}
    train, val = arrays["train_images"], arrays["val_images"]
    labels, val_labels = arrays["train_targets"], arrays["val_targets"]
    if train.ndim == 3:
        train = train[..., None]
    if val.ndim == 3:
        val = val[..., None]
    if train.shape[1:] != (128, 128, 1) or val.shape[1:] != (128, 128, 1):
        raise ValueError("Images must have shape (N, 128, 128) or (N, 128, 128, 1)")
    if labels.ndim != 2 or labels.shape[1] < 2 or val_labels.shape[1] != labels.shape[1]:
        raise ValueError("Targets must be one-hot arrays with the same class count")
    if len(train) != len(labels) or len(val) != len(val_labels):
        raise ValueError("Image and target counts differ")
    if train.min() < 0 or train.max() > 255 or val.min() < 0 or val.max() > 255:
        raise ValueError("Images must use the 0-255 intensity range")
    return train.astype("float32"), labels.astype("float32"), val.astype("float32") / 255, val_labels.astype("float32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with the four named .npy arrays")
    parser.add_argument("--model", choices=BUILDERS, default="seven_conv")
    parser.add_argument("--output", type=Path, default=Path("Classification/weights"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs-first", type=int, default=30)
    parser.add_argument("--epochs-second", type=int, default=0,
                        help="Further epochs at 1e-7 after reloading the best checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial-weights", type=Path)
    parser.add_argument("--imagenet-weights", action="store_true",
                        help="Initialize MobileNetV2 backbone from ImageNet")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs_first < 1 or args.epochs_second < 0:
        parser.error("batch size and first-stage epochs must be positive")
    if args.imagenet_weights and args.model != "mobilenet_v2":
        parser.error("--imagenet-weights applies only to mobilenet_v2")

    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    train, labels, val, val_labels = load_data(args.data)
    model = BUILDERS[args.model](
        num_classes=labels.shape[1], **({"imagenet_weights": args.imagenet_weights}
                                     if args.model == "mobilenet_v2" else {})
    )
    if args.initial_weights:
        model.load_weights(args.initial_weights)

    # Pixel shifts are absolute distances for 128-pixel crops. Validation is
    # normalized once and never augmented.
    augment = tf.keras.preprocessing.image.ImageDataGenerator(
        width_shift_range=20, height_shift_range=20, shear_range=8,
        rotation_range=180, brightness_range=(0.5, 1.5), zoom_range=0.5,
        rescale=1 / 255, fill_mode="nearest",
    )
    train_batches = augment.flow(train, labels, batch_size=args.batch_size, seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / f"{args.model}.weights.h5"

    class BestValidationWeights(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.best = float("inf")

        def on_epoch_end(self, epoch, logs=None):
            value = (logs or {}).get("val_loss")
            if value is not None and value < self.best:
                self.best = value
                self.model.save_weights(checkpoint)

    best_weights = BestValidationWeights()

    for learning_rate, epochs in ((1e-6, args.epochs_first), (1e-7, args.epochs_second)):
        if not epochs:
            continue
        if learning_rate == 1e-7:
            model.load_weights(checkpoint)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="categorical_crossentropy", metrics=["accuracy"],
        )
        model.fit(
            train_batches, validation_data=(val, val_labels), epochs=epochs,
            steps_per_epoch=max(1, len(train) // args.batch_size),
            callbacks=[best_weights],
        )
    print(f"Best weights: {checkpoint}")


if __name__ == "__main__":
    main()
