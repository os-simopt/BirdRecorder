"""Image classifiers for 128 x 128 grayscale crops.

Both builders return an uncompiled Keras model. Class order is determined by
the target columns supplied at training time; keep that order at inference.
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers


def seven_conv(num_classes=4, weight_decay=1e-8, dropout=0.35):
    """One full-resolution convolution followed by six stride-two convolutions."""
    image = keras.Input(shape=(128, 128, 1))
    x = layers.AveragePooling2D(
        pool_size=2, strides=1, padding="same", name="serving_default_input_1"
    )(image)
    x = layers.Conv2D(
        64, 3, padding="same", kernel_regularizer=regularizers.l2(weight_decay)
    )(x)
    x = layers.LeakyReLU(0.01)(x)
    for _ in range(6):
        x = layers.Conv2D(
            64, 3, strides=2, padding="same", kernel_regularizer=regularizers.l2(weight_decay)
        )(x)
        x = layers.LeakyReLU(0.01)(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(dropout)(x)
    output = layers.Dense(
        num_classes, activation="softmax", kernel_regularizer=regularizers.l2(weight_decay),
        name="StatefulPartitionedCall",
    )(x)
    return keras.Model(image, output, name="seven_conv")


def mobilenet_v2(num_classes=4, weight_decay=1e-8, dropout=0.35,
                 imagenet_weights=False):
    """Trainable grayscale-to-RGB projection, MobileNetV2 and a compact head."""
    image = keras.Input(shape=(128, 128, 1))
    x = layers.Conv2D(3, 1, padding="same", use_bias=True)(image)
    backbone = keras.applications.MobileNetV2(
        input_shape=(128, 128, 3), include_top=False,
        weights="imagenet" if imagenet_weights else None,
    )
    x = backbone(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(
        x.shape[-1] // 2, activation="relu", kernel_regularizer=regularizers.l2(weight_decay)
    )(x)
    x = layers.Dropout(dropout)(x)
    output = layers.Dense(
        num_classes, activation="softmax", kernel_regularizer=regularizers.l2(weight_decay),
        name="StatefulPartitionedCall",
    )(x)
    return keras.Model(image, output, name="mobilenet_v2_grayscale")


BUILDERS = {"seven_conv": seven_conv, "mobilenet_v2": mobilenet_v2}
