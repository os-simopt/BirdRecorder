# BirdRecorder models and examples

## Why BirdRecorder

Wind power protects the climate, but turbines can kill protected birds. BirdRecorder is a camera-based system developed at ZSW (Zentrum für Sonnenenergie- und Wasserstoff-Forschung Baden-Württemberg), a non-profit research foundation. It is built to detect birds early enough that a turbine only has to slow down when there is a real risk. The focus so far is the red kite.

- Development funded by the German Federal Agency for Nature Conservation (BfN) and the Baden-Württemberg Ministry of the Environment
- Awarded "KI-Champion BW 2023"
- Field campaign in wind farms started in 2026

## About this repository

This repository contains standalone training, inference and evaluation scripts for grayscale crop classification and single-class SSD300 detection. The existing introductory notebook and small NumPy example arrays remain in `Classification/`.

## Layout

```text
Classification/
  01_birds_cnn.ipynb       introductory notebook
  models.py                seven-convolution and MobileNetV2 classifiers
  train.py                 train from four NumPy arrays
  predict.py               classify grayscale crops
  data/                    small example arrays
  weights/                 local checkpoints (ignored by Git)
Detection/
  model.py                 SSD300 with a ResNet-34 backbone
  ssd_boxes.py             8,732 default boxes and decoder
  train.py                 train from COCO-style images and annotations
  predict.py               tiled RGB inference and GREEDYNMM fusion
  evaluate.py              per-image one-to-one box matching
  weights/                 model-only checkpoint and local training files
```

## Installation

Use a Python environment supported by your installed TensorFlow and PyTorch wheels. Install only the dependencies for the examples you intend to run:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-detection.txt
```

GPU builds of PyTorch may require a platform-specific installation. `Detection/evaluate.py` needs only Python's standard library.
For the introductory notebook, install `requirements-notebook.txt` as well.

## Crop classification

Each data array contains 128 × 128 grayscale crops with pixel intensities in `[0, 255]`. Each target array contains one-hot rows in a consistent class order. The supplied `Classification/data/` arrays are small examples for trying the scripts, not a full training set.

```bash
python Classification/train.py --data Classification/data --model seven_conv \
  --epochs-first 30 --epochs-second 10
python Classification/train.py --data Classification/data --model mobilenet_v2 \
  --imagenet-weights --epochs-first 30 --epochs-second 10
python Classification/predict.py crop.png --model seven_conv \
  --weights Classification/weights/seven_conv.weights.h5
```

Both models use batch size 256 by default, L2 coefficient `1e-8`, dropout `0.35`, Adam learning rates `1e-6` then `1e-7`, and validation-loss checkpointing. Augmentation uses shifts of 20 pixels, shear of 8 degrees, rotation of 180 degrees, brightness `[0.5, 1.5]`, and zoom factor `0.5`. The second learning-rate phase is optional and loads the first phase's best weights. `Classification/models.py` builds the exact layer layouts used by these scripts; the introductory notebook has its own simpler example architecture.

Prediction labels default to `class_0` through `class_3`. If you pass `--classes`, the names must follow the target-column order of the specific weights file. Do not infer class order from the file name.

## SSD300 detection

The included `Detection/weights/epoch_10_model.pt` contains the selected single-class SSD300 model weights. The larger original training checkpoint is kept locally and ignored by Git. The scripts construct a ResNet-34 backbone with one foreground class and one background class.

```bash
python Detection/predict.py frame.png --confidence 0.40 --output Detection/results
```

Inference converts each input to RGB, normalizes channels with mean `(0.67746409, 0.67991948, 0.68414294)` and standard deviation `(0.24862374, 0.24328793, 0.24145033)`, divides it into 300 × 300 tiles with 10% overlap, and merges overlapping detections with GREEDYNMM at intersection-over-smaller-area `0.5`. The output is one text file per image with lines `avian confidence x1 y1 x2 y2`. Inputs that are Bayer mosaics need to be demosaiced before this RGB interface.

The confidence threshold used for an evaluation set can be chosen independently of a tracking threshold. For example:

```bash
python Detection/evaluate.py \
  --ground-truth /path/to/input_testset/ground-truth \
  --predictions /path/to/input_testset/detection-results \
  --confidence 0.40 --iou 0.10
```

The evaluator ranks predictions within each image by confidence, greedily matches each annotated box at most once and reports TP, FP, FN, precision, recall, F1 and FP per image. Ground-truth class `sonstiges` is excluded by default. Detections overlapping an excluded annotation still count as false positives unless they match an included annotation. The two directories must contain files with the same basenames.

Training accepts a COCO-style directory with `train2017/` images and `annotations/instances_train2017.json` (category ID `1`, xywh boxes). The standalone loader uses horizontal flips and PIL image resizing. It does not reproduce specialized DALI augmentation or distributed training behavior; resulting weights can differ from checkpoints trained with those pipelines.

```bash
python Detection/train.py --data /path/to/coco-layout --epochs 100 \
  --batch-size 32 --learning-rate 0.0026 --milestones 34 68
```

The SSD optimizer is SGD with momentum `0.9`, weight decay `5e-4`, and a learning-rate factor of `0.1` at epochs 34 and 68. It matches each ground-truth box to its best default box, uses IoU `> 0.5` for remaining positive matches, and trains with Smooth L1 location loss plus cross entropy with `3:1` hard-negative mining. An epoch checkpoint is saved after every epoch; select a checkpoint with a separate validation set.
The ResNet-34 backbone starts from ImageNet weights and may download them on its first run; `--no-pretrained` starts from random weights.

## Weights and licenses

The model-only SSD checkpoint is included. Larger training checkpoints, classifier weight files, generated detections and local Python environments are ignored by Git. See the README files in both `weights/` directories for expected names and formats. The repository's own license is AGPL-3.0. `Detection/model.py` and the derived box layout are based on NVIDIA's Apache-2.0 SSD300 implementation; see [Detection/THIRD_PARTY.md](Detection/THIRD_PARTY.md).
