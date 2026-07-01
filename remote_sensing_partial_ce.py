import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF


IGNORE_INDEX = -1
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PartialCrossEntropyLoss(nn.Module):
    """Cross entropy over labeled pixels only."""

    def __init__(self, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, point_labels: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4:
            raise ValueError(f"logits must be [B, C, H, W], got {tuple(logits.shape)}")
        if point_labels.ndim != 3:
            raise ValueError(
                f"point_labels must be [B, H, W], got {tuple(point_labels.shape)}"
            )
        if logits.shape[0] != point_labels.shape[0] or logits.shape[2:] != point_labels.shape[1:]:
            raise ValueError("logits and point_labels spatial shapes do not match")

        valid = point_labels != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        class_count = logits.shape[1]
        valid_logits = logits.permute(0, 2, 3, 1)[valid]
        valid_labels = point_labels[valid].long()
        if valid_labels.min() < 0 or valid_labels.max() >= class_count:
            raise ValueError("point labels contain class ids outside the logit class range")
        return F.cross_entropy(valid_logits, valid_labels)


def sample_point_labels(
    dense_mask: torch.Tensor,
    num_classes: int,
    points_per_class: int,
    strategy: str = "class_balanced",
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Create sparse point labels from a dense mask.

    dense_mask: [H, W] tensor with class ids.
    Returns [H, W] tensor with class ids at sampled points and ignore_index elsewhere.
    """

    if dense_mask.ndim != 2:
        raise ValueError("dense_mask must be [H, W]")

    point_labels = torch.full_like(dense_mask, fill_value=ignore_index)
    valid_pixels = (dense_mask >= 0) & (dense_mask < num_classes)
    valid_indices = valid_pixels.nonzero(as_tuple=False)

    if valid_indices.numel() == 0 or points_per_class <= 0:
        return point_labels

    if strategy == "uniform":
        total_points = min(points_per_class * num_classes, valid_indices.shape[0])
        selected = valid_indices[torch.randperm(valid_indices.shape[0])[:total_points]]
        point_labels[selected[:, 0], selected[:, 1]] = dense_mask[selected[:, 0], selected[:, 1]]
        return point_labels

    if strategy != "class_balanced":
        raise ValueError("strategy must be 'uniform' or 'class_balanced'")

    for class_id in range(num_classes):
        class_indices = (dense_mask == class_id).nonzero(as_tuple=False)
        if class_indices.numel() == 0:
            continue
        count = min(points_per_class, class_indices.shape[0])
        selected = class_indices[torch.randperm(class_indices.shape[0])[:count]]
        point_labels[selected[:, 0], selected[:, 1]] = class_id
    return point_labels


class RemoteSensingSegmentationDataset(Dataset):
    def __init__(
        self,
        root: Path,
        split: str,
        num_classes: int,
        image_size: int,
        points_per_class: int,
        sampling_strategy: str,
    ):
        self.root = Path(root)
        self.split = split
        self.num_classes = num_classes
        self.image_size = image_size
        self.points_per_class = points_per_class
        self.sampling_strategy = sampling_strategy

        image_dir = self.root / split / "images"
        mask_dir = self.root / split / "masks"
        if not image_dir.exists() or not mask_dir.exists():
            raise FileNotFoundError(
                f"Expected {image_dir} and {mask_dir}. See README.md for layout."
            )

        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        self.samples: List[Tuple[Path, Path]] = []
        for image_path in images:
            candidates = [mask_dir / f"{image_path.stem}{ext}" for ext in IMAGE_EXTENSIONS]
            mask_path = next((p for p in candidates if p.exists()), None)
            if mask_path is not None:
                self.samples.append((image_path, mask_path))

        if not self.samples:
            raise FileNotFoundError(f"No image/mask pairs found under {self.root / split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        image_path, mask_path = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        mask = self._load_mask(mask_path)

        image = TF.resize(image, [self.image_size, self.image_size], antialias=True)
        mask = TF.resize(mask, [self.image_size, self.image_size], interpolation=Image.Resampling.NEAREST)

        image_tensor = TF.to_tensor(image)
        dense_mask = torch.from_numpy(np.array(mask, dtype=np.int64))
        point_labels = sample_point_labels(
            dense_mask=dense_mask,
            num_classes=self.num_classes,
            points_per_class=self.points_per_class,
            strategy=self.sampling_strategy,
        )
        return {"image": image_tensor, "mask": dense_mask, "points": point_labels}

    @staticmethod
    def _load_mask(mask_path: Path) -> Image.Image:
        mask = Image.open(mask_path)
        if mask.mode == "RGB":
            raise ValueError(
                f"{mask_path} is RGB. Convert color masks to class-id masks before training."
            )
        return mask


class SyntheticRemoteSensingDataset(Dataset):
    """Procedural remote-sensing-like segmentation data for smoke tests."""

    def __init__(
        self,
        length: int,
        image_size: int,
        num_classes: int,
        points_per_class: int,
        sampling_strategy: str,
        seed: int,
    ):
        self.length = length
        self.image_size = image_size
        self.num_classes = num_classes
        self.points_per_class = points_per_class
        self.sampling_strategy = sampling_strategy
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + index)
        mask = self._make_mask(rng)
        image = self._render_image(mask, rng)
        image_tensor = TF.to_tensor(image)
        dense_mask = torch.from_numpy(mask.astype(np.int64))
        point_labels = sample_point_labels(
            dense_mask,
            num_classes=self.num_classes,
            points_per_class=self.points_per_class,
            strategy=self.sampling_strategy,
        )
        return {"image": image_tensor, "mask": dense_mask, "points": point_labels}

    def _make_mask(self, rng: np.random.Generator) -> np.ndarray:
        size = self.image_size
        mask_img = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(mask_img)

        # Class 1: vegetation/crop patches.
        for _ in range(8):
            x0 = int(rng.integers(0, size - 16))
            y0 = int(rng.integers(0, size - 16))
            x1 = min(size, x0 + int(rng.integers(14, size // 2)))
            y1 = min(size, y0 + int(rng.integers(14, size // 2)))
            draw.rectangle([x0, y0, x1, y1], fill=1 % self.num_classes)

        # Class 2: water or bare soil blobs.
        if self.num_classes > 2:
            for _ in range(4):
                x = int(rng.integers(0, size))
                y = int(rng.integers(0, size))
                r = int(rng.integers(8, max(9, size // 5)))
                draw.ellipse([x - r, y - r, x + r, y + r], fill=2)

        # Class 3: thin road/building-like structures.
        if self.num_classes > 3:
            for _ in range(5):
                x0 = int(rng.integers(0, size))
                y0 = int(rng.integers(0, size))
                x1 = int(rng.integers(0, size))
                y1 = int(rng.integers(0, size))
                width = int(rng.integers(2, 6))
                draw.line([x0, y0, x1, y1], fill=3, width=width)

        mask = np.array(mask_img, dtype=np.int64)
        return np.clip(mask, 0, self.num_classes - 1)

    def _render_image(self, mask: np.ndarray, rng: np.random.Generator) -> Image.Image:
        palette = np.array(
            [
                [118, 116, 89],
                [58, 135, 70],
                [61, 113, 153],
                [185, 178, 166],
                [158, 92, 69],
                [205, 200, 106],
                [80, 80, 80],
            ],
            dtype=np.float32,
        )
        colors = palette[np.arange(self.num_classes) % len(palette)]
        image = colors[mask]
        noise = rng.normal(0, 18, size=image.shape)
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(image)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SmallUNet(nn.Module):
    def __init__(self, num_classes: int, base_channels: int = 32):
        super().__init__()
        self.enc1 = ConvBlock(3, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.up2(e3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


@dataclass
class Metrics:
    mean_iou: float
    pixel_accuracy: float
    per_class_iou: List[float]


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> Metrics:
    pred = pred.detach().cpu().view(-1)
    target = target.detach().cpu().view(-1)
    valid = (target >= 0) & (target < num_classes)
    pred = pred[valid]
    target = target[valid]

    ious: List[float] = []
    for class_id in range(num_classes):
        pred_c = pred == class_id
        target_c = target == class_id
        intersection = (pred_c & target_c).sum().item()
        union = (pred_c | target_c).sum().item()
        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append(intersection / union)

    accuracy = (pred == target).float().mean().item() if target.numel() else 0.0
    valid_ious = [x for x in ious if not np.isnan(x)]
    mean_iou = float(np.mean(valid_ious)) if valid_ious else 0.0
    return Metrics(mean_iou=mean_iou, pixel_accuracy=accuracy, per_class_iou=ious)


def merge_metrics(batch_metrics: Sequence[Metrics], num_classes: int) -> Metrics:
    if not batch_metrics:
        return Metrics(0.0, 0.0, [0.0] * num_classes)
    return Metrics(
        mean_iou=float(np.mean([m.mean_iou for m in batch_metrics])),
        pixel_accuracy=float(np.mean([m.pixel_accuracy for m in batch_metrics])),
        per_class_iou=[
            float(np.nanmean([m.per_class_iou[c] for m in batch_metrics]))
            for c in range(num_classes)
        ],
    )


def make_loaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader]:
    if args.synthetic:
        train_ds = SyntheticRemoteSensingDataset(
            length=args.synthetic_train_size,
            image_size=args.image_size,
            num_classes=args.num_classes,
            points_per_class=args.points_per_class,
            sampling_strategy=args.sampling_strategy,
            seed=args.seed,
        )
        val_ds = SyntheticRemoteSensingDataset(
            length=args.synthetic_val_size,
            image_size=args.image_size,
            num_classes=args.num_classes,
            points_per_class=args.points_per_class,
            sampling_strategy=args.sampling_strategy,
            seed=args.seed + 10_000,
        )
    else:
        if args.data_root is None:
            raise ValueError("Pass --data-root or use --synthetic for the smoke test.")
        root = Path(args.data_root)
        train_ds = RemoteSensingSegmentationDataset(
            root=root,
            split="train",
            num_classes=args.num_classes,
            image_size=args.image_size,
            points_per_class=args.points_per_class,
            sampling_strategy=args.sampling_strategy,
        )
        val_ds = RemoteSensingSegmentationDataset(
            root=root,
            split="val",
            num_classes=args.num_classes,
            image_size=args.image_size,
            points_per_class=args.points_per_class,
            sampling_strategy=args.sampling_strategy,
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> Metrics:
    model.eval()
    all_metrics: List[Metrics] = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)
            logits = model(image)
            pred = logits.argmax(dim=1)
            all_metrics.append(compute_metrics(pred, mask, num_classes))
    return merge_metrics(all_metrics, num_classes)


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader, val_loader = make_loaders(args)

    model = SmallUNet(num_classes=args.num_classes, base_channels=args.base_channels).to(device)
    criterion = PartialCrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"device={device}")
    print(
        f"num_classes={args.num_classes} points_per_class={args.points_per_class} "
        f"sampling={args.sampling_strategy}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            image = batch["image"].to(device)
            points = batch["points"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(image)
            loss = criterion(logits, points)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / max(1, len(train_loader))
        metrics = evaluate(model, val_loader, device, args.num_classes)
        iou_text = ", ".join(
            "nan" if np.isnan(v) else f"{v:.3f}" for v in metrics.per_class_iou
        )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} "
            f"val_mIoU={metrics.mean_iou:.4f} val_acc={metrics.pixel_accuracy:.4f} "
            f"per_class_iou=[{iou_text}]"
        )

    if args.save_model:
        output_path = Path(args.save_model)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "num_classes": args.num_classes,
                "base_channels": args.base_channels,
                "args": vars(args),
            },
            output_path,
        )
        print(f"saved_model={output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Point-supervised remote sensing segmentation with partial cross entropy."
    )
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Run a procedural smoke test dataset.")
    parser.add_argument("--synthetic-train-size", type=int, default=64)
    parser.add_argument("--synthetic-val-size", type=int, default=16)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--points-per-class", type=int, default=20)
    parser.add_argument(
        "--sampling-strategy",
        choices=["uniform", "class_balanced"],
        default="class_balanced",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-model", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
