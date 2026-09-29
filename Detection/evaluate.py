"""Evaluate text detections against per-image box annotations.

Each ground-truth line: ``class x1 y1 x2 y2``.
Each detection line: ``class confidence x1 y1 x2 y2``.
Predictions are ranked by confidence within each image; each annotation can
match only one prediction. Unmatched predictions are false positives.
"""

import argparse
from pathlib import Path


def box_iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def read_boxes(path, *, detections, ignored):
    items = []
    if not path.exists():
        return items
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != (6 if detections else 5):
            raise ValueError(f"{path}:{lineno}: expected class, {'score, ' if detections else ''}four coordinates")
        if not detections and fields[0] in ignored:
            continue
        score = float(fields[1]) if detections else 1.0
        box = tuple(map(float, fields[2:] if detections else fields[1:]))
        items.append((score, box))
    return items


def evaluate(ground_truth, predictions, threshold=0.4, iou_threshold=0.1,
             ignored=("sonstiges",)):
    ground_files = sorted(ground_truth.glob("*.txt"))
    if not ground_files:
        raise ValueError(f"No ground-truth text files in {ground_truth}")
    tp = fp = gt_count = 0
    for path in ground_files:
        boxes = [box for _, box in read_boxes(path, detections=False, ignored=ignored)]
        gt_count += len(boxes)
        matched = set()
        detections = read_boxes(predictions / path.name, detections=True, ignored=ignored)
        for _, prediction in sorted((item for item in detections if item[0] >= threshold),
                                    key=lambda item: item[0], reverse=True):
            candidates = ((box_iou(prediction, box), index) for index, box in enumerate(boxes)
                          if index not in matched)
            best_iou, best_index = max(candidates, default=(0.0, -1))
            if best_iou >= iou_threshold and best_index >= 0:
                matched.add(best_index)
                tp += 1
            else:
                fp += 1
    fn = gt_count - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / gt_count if gt_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(images=len(ground_files), annotations=gt_count, tp=tp, fp=fp, fn=fn,
                precision=precision, recall=recall, f1=f1, fp_per_image=fp / len(ground_files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.1)
    parser.add_argument("--ignore-class", action="append", default=["sonstiges"])
    args = parser.parse_args()
    result = evaluate(args.ground_truth, args.predictions, args.confidence,
                      args.iou, args.ignore_class)
    for key, value in result.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
