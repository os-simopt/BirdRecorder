"""Train the single-class SSD300 model from COCO-style image annotations.

Expected layout: ROOT/train2017/*.png and ROOT/annotations/instances_train2017.json.
The annotations contain image records and xywh bounding boxes with category_id 1.
This script uses a portable PIL data loader and horizontal flips; specialized
GPU/DALI augmentation pipelines may produce different optimization trajectories.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


MEAN = (0.67746409, 0.67991948, 0.68414294)
STD = (0.24862374, 0.24328793, 0.24145033)


def match_boxes(anchors, boxes):
    """Force each object onto its best anchor, then match remaining IoU > .5."""
    import torch
    xy = anchors[:, :2]
    wh = anchors[:, 2:]
    anchor_corners = torch.cat((xy - wh / 2, xy + wh / 2), dim=1)
    encoded = anchors.clone()
    labels = torch.zeros(len(anchors), dtype=torch.long)
    if len(boxes) == 0:
        return encoded, labels
    left_top = torch.maximum(boxes[:, None, :2], anchor_corners[None, :, :2])
    right_bottom = torch.minimum(boxes[:, None, 2:], anchor_corners[None, :, 2:])
    intersection = (right_bottom - left_top).clamp(min=0).prod(dim=2)
    box_area = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1)
    anchor_area = (anchor_corners[:, 2:] - anchor_corners[:, :2]).prod(dim=1)
    iou = intersection / (box_area[:, None] + anchor_area[None, :] - intersection).clamp(min=1e-12)
    best_overlap, best_gt = iou.max(dim=0)
    _, forced_anchor = iou.max(dim=1)
    best_overlap[forced_anchor] = 2
    best_gt[forced_anchor] = torch.arange(len(boxes))
    positive = best_overlap > 0.5
    labels[positive] = 1
    assigned = boxes[best_gt[positive]]
    encoded[positive, :2] = (assigned[:, :2] + assigned[:, 2:]) / 2
    encoded[positive, 2:] = assigned[:, 2:] - assigned[:, :2]
    return encoded, labels


class CocoImages:
    def __init__(self, root, split, augment=False):
        from ssd_boxes import default_boxes
        self.root = root / split
        with (root / "annotations" / f"instances_{split}.json").open() as stream:
            coco = json.load(stream)
        self.images = coco["images"]
        self.annotations = defaultdict(list)
        for annotation in coco["annotations"]:
            if annotation.get("category_id") == 1 and not annotation.get("ignore", 0) and not annotation.get("iscrowd", 0):
                self.annotations[annotation["image_id"]].append(annotation["bbox"])
        self.anchors = default_boxes("cpu")
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        import torch
        info = self.images[index]
        with Image.open(self.root / info["file_name"]) as source:
            image = source.convert("RGB").resize((300, 300), Image.Resampling.BICUBIC)
        boxes = []
        for x, y, width, height in self.annotations[info["id"]]:
            boxes.append([x / info["width"], y / info["height"],
                          (x + width) / info["width"], (y + height) / info["height"]])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4).clamp_(0, 1)
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            boxes[:, [0, 2]] = 1 - boxes[:, [2, 0]]
        pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
        mean = torch.tensor(MEAN)[:, None, None]
        std = torch.tensor(STD)[:, None, None]
        locations, labels = match_boxes(self.anchors, boxes)
        return (pixels - mean) / std, locations.T.contiguous(), labels


class MultiBoxLoss:
    """Smooth L1 location loss plus 3:1 hard-negative-mined cross entropy."""
    def __init__(self, anchors):
        self.anchors = anchors.T[None]

    def __call__(self, predicted_locations, predicted_logits, locations, labels):
        import torch
        import torch.nn.functional as functional
        anchors = self.anchors.to(locations.device)
        target_xy = (locations[:, :2] - anchors[:, :2]) / anchors[:, 2:] / 0.1
        target_wh = (locations[:, 2:] / anchors[:, 2:]).clamp(min=1e-8).log() / 0.2
        target = torch.cat((target_xy, target_wh), dim=1)
        positive = labels > 0
        pos_count = positive.sum(dim=1)
        loc_loss = functional.smooth_l1_loss(predicted_locations, target, reduction="none")
        loc_loss = (loc_loss.sum(dim=1) * positive).sum(dim=1)
        confidence = functional.cross_entropy(predicted_logits, labels, reduction="none")
        negatives = confidence.clone()
        negatives[positive] = 0
        ranking = negatives.argsort(dim=1, descending=True).argsort(dim=1)
        negative_mask = ranking < (3 * pos_count).clamp(max=labels.shape[1])[:, None]
        conf_loss = (confidence * (positive | negative_mask)).sum(dim=1)
        return (((loc_loss + conf_loss) / pos_count.clamp(min=1)) * (pos_count > 0)).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("Detection/weights"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2.6e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--milestones", nargs="+", type=int, default=[34, 68])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Initialize ResNet-34 randomly instead of loading ImageNet weights")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("epochs must be positive and SSD batch size must be at least 2")

    import torch
    from torch.utils.data import DataLoader
    from model import ResNet, SSD300
    from ssd_boxes import default_boxes

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = SSD300(label_num=1, backbone=ResNet(
        "resnet34", weights=None if args.no_pretrained else "IMAGENET1K_V1"
    )).to(device)
    dataset = CocoImages(args.data, "train2017", augment=True)
    if len(dataset) < args.batch_size:
        parser.error("the training set must contain at least one full batch")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, drop_last=True)
    loss_function = MultiBoxLoss(default_boxes(device))
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate,
                                momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones,
                                                     gamma=0.1)
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, locations, labels in loader:
            images, locations, labels = images.to(device), locations.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            ploc, plabel = model(images)
            loss = loss_function(ploc, plabel, locations, labels)
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        destination = args.output / f"epoch_{epoch}.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch}, destination)
        print(f"epoch {epoch}: loss={total / max(1, len(loader)):.6f}; saved {destination}")


if __name__ == "__main__":
    main()
