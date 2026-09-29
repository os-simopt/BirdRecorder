"""SSD300 default boxes and box decoding (NVIDIA SSD300 layout)."""

# The box layout follows the Apache-2.0 NVIDIA SSD300 implementation; see
# Detection/THIRD_PARTY.md for attribution.
import math

import torch


def default_boxes(device):
    sizes = [38, 19, 10, 5, 3, 1]
    steps = [8, 16, 32, 64, 100, 300]
    scales = [21, 45, 99, 153, 207, 261, 315]
    ratios = [[2], [2, 3], [2, 3], [2, 3], [2], [2]]
    boxes = []
    for level, feature_size in enumerate(sizes):
        s1, s2 = scales[level] / 300, scales[level + 1] / 300
        dimensions = [(s1, s1), (math.sqrt(s1 * s2),) * 2]
        for ratio in ratios[level]:
            dimensions.extend([(s1 * math.sqrt(ratio), s1 / math.sqrt(ratio)),
                               (s1 / math.sqrt(ratio), s1 * math.sqrt(ratio))])
        for width, height in dimensions:
            for row in range(feature_size):
                for column in range(feature_size):
                    boxes.append(((column + 0.5) * steps[level] / 300,
                                  (row + 0.5) * steps[level] / 300, width, height))
    return torch.tensor(boxes, dtype=torch.float32, device=device).clamp_(0, 1)


def decode(locations, logits, anchors):
    """Return normalized xyxy boxes and foreground probabilities."""
    loc = locations.float().permute(0, 2, 1)
    xy = 0.1 * loc[..., :2] * anchors[None, :, 2:] + anchors[None, :, :2]
    wh = torch.exp(0.2 * loc[..., 2:]) * anchors[None, :, 2:]
    boxes = torch.cat((xy - wh / 2, xy + wh / 2), dim=-1)
    scores = torch.softmax(logits.float().permute(0, 2, 1), dim=-1)[..., 1]
    return boxes, scores
