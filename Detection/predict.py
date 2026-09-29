"""Run a single-class SSD300 detector on tiled RGB images.

Example: python Detection/predict.py image.png --checkpoint Detection/weights/epoch_10_model.pt
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


MEAN = (0.67746409, 0.67991948, 0.68414294)
STD = (0.24862374, 0.24328793, 0.24145033)


def load_detector(path, device, allow_pickle=False):
    import torch
    from model import ResNet, SSD300
    model = SSD300(label_num=1, backbone=ResNet("resnet34", weights=None))
    checkpoint = torch.load(path, map_location="cpu", weights_only=not allow_pickle)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def predict_image(image, model, device, confidence, batch_size):
    import torch
    from sahi.postprocess.combine import GreedyNMMPostprocess
    from sahi.prediction import ObjectPrediction
    from sahi.slicing import get_slice_bboxes
    from ssd_boxes import decode, default_boxes

    width, height = image.size
    tiles = get_slice_bboxes(height, width, slice_height=300, slice_width=300,
                             overlap_height_ratio=0.1, overlap_width_ratio=0.1,
                             auto_slice_resolution=False)
    mean = torch.tensor(MEAN, device=device)[None, :, None, None]
    std = torch.tensor(STD, device=device)[None, :, None, None]
    anchors = default_boxes(device)
    results = []
    for start in range(0, len(tiles), batch_size):
        positions = tiles[start:start + batch_size]
        crops = []
        for left, top, right, bottom in positions:
            crop = image.crop((left, top, right, bottom))
            if crop.size != (300, 300):
                crop = crop.resize((300, 300), Image.Resampling.BICUBIC)
            crops.append(torch.from_numpy(np.asarray(crop, dtype=np.uint8).copy())
                         .permute(2, 0, 1))
        batch = torch.stack(crops).to(device=device, dtype=torch.float32) / 255
        batch = (batch - mean) / std
        with torch.inference_mode():
            loc, logits = model(batch)
            boxes, scores = decode(loc, logits, anchors)
        for position, per_boxes, per_scores in zip(positions, boxes, scores):
            left, top, right, bottom = position
            tile_width, tile_height = right - left, bottom - top
            # The original tiled inference rejects boxes near a tile border.
            keep = ((per_scores >= confidence) & (per_boxes[:, 0] > 0.02)
                    & (per_boxes[:, 1] > 0.02) & (per_boxes[:, 2] < 0.98)
                    & (per_boxes[:, 3] < 0.98))
            for box, score in zip(per_boxes[keep].cpu().tolist(), per_scores[keep].cpu().tolist()):
                xyxy = [max(0, min(width, left + box[0] * tile_width)),
                        max(0, min(height, top + box[1] * tile_height)),
                        max(0, min(width, left + box[2] * tile_width)),
                        max(0, min(height, top + box[3] * tile_height))]
                if xyxy[0] < xyxy[2] and xyxy[1] < xyxy[3]:
                    results.append(ObjectPrediction(bbox=xyxy, category_id=1,
                                                    category_name="avian", score=score))
    if len(results) > 1:
        results = GreedyNMMPostprocess(match_threshold=0.5, match_metric="IOS",
                                       class_agnostic=False)(results)
    return sorted(results, key=lambda prediction: prediction.score.value, reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("Detection/weights/epoch_10_model.pt"))
    parser.add_argument("--allow-pickle-checkpoint", action="store_true",
                        help="Allow a trusted training checkpoint containing optimizer state")
    parser.add_argument("--output", type=Path, default=Path("Detection/results"))
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.confidence <= 1:
        parser.error("batch size must be positive and confidence in [0, 1]")

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = load_detector(args.checkpoint, device, args.allow_pickle_checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        with Image.open(path) as source:
            image = source.convert("RGB")
        predictions = predict_image(image, model, device, args.confidence, args.batch_size)
        destination = args.output / f"{path.stem}.txt"
        destination.write_text("".join(
            f"avian {prediction.score.value:.8f} "
            + " ".join(f"{value:.6f}" for value in prediction.bbox.to_xyxy()) + "\n"
            for prediction in predictions
        ))
        print(f"{path}: {len(predictions)} detections -> {destination}")


if __name__ == "__main__":
    main()
