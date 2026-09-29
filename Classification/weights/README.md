# Local classifier weights

Weight files in this directory are excluded from Git.

- `seven_conv_example.weights.h5` has the seven-convolution shape and four
  output classes. Its run identifier is
  `resNet_milan_noStride_dropout3_maxfm64_minbatchsize256_fm64_minres2_wd8_03c_train-seq_scratch_03`.
  It is an example checkpoint from a separate training run;
  it is not evidence of a particular measured accuracy.
- `mobilenet_v2_legacy.h5` is a legacy Keras HDF5 weights file with a grayscale
  projection, MobileNetV2 backbone, and four-class head. It was written with
  Keras 2.14. Its run identifier is
  `resNet_milan_noStride_dropout3_minbatchsize256_wd8_retrain_mobilenetv2_10c_single-gpu-1_speedup_02e_testfeld-2024`.
  A compatible TensorFlow/Keras version may be needed to load it.

SHA-256 values:

```text
seven_conv_example.weights.h5  5eee19e44003b5fd9fd3e79b7d1f7783a307c1f108391e8f090042935293cabc
mobilenet_v2_legacy.h5       a7e1b0daad449ff17f09cb41971e03bf5b0837589df9f69d884847108a252ee1
```

The class-column order of these historical files must be checked against their
training labels before using human-readable class names in prediction output.
