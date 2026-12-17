"""Train the MPIE four-class segmentation baseline.

Expected layout:
dataset/
  images/train/*.jpg (or png/webp)
  images/val/*.jpg
  masks/train/*.png
  masks/val/*.png

Each mask is a single-channel PNG with pixel values 0, 1, 2, or 3:
0 background, 1 panel artwork, 2 dialogue/text, 3 gutter/separator.
Image and mask filenames must share the same stem.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

try:
    from .mpie_model import MPIEUNet
except ImportError:
    from mpie_model import MPIEUNet


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class SegmentationDataset(Dataset):
    def __init__(self, root: Path, split: str, size: int):
        self.image_dir = root / "images" / split
        self.mask_dir = root / "masks" / split
        self.size = size
        self.images = sorted(
            p for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ) if self.image_dir.exists() else []
        self.pairs = []
        missing = []
        for image_path in self.images:
            mask_path = self.mask_dir / (image_path.stem + ".png")
            if mask_path.exists():
                self.pairs.append((image_path, mask_path))
            else:
                missing.append(image_path.name)
        if missing:
            print(f"[{split}] {len(missing)} images have no matching mask.")
        if not self.pairs:
            raise RuntimeError(
                f"No image/mask pairs for split '{split}'. "
                f"Expected images in {self.image_dir} and masks in {self.mask_dir}."
            )

    def __len__(self):
        return len(self.pairs)

    def _letterbox(self, image, is_mask=False):
        resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
        image.thumbnail((self.size, self.size), resample)
        mode = "L" if is_mask else "RGB"
        canvas = Image.new(mode, (self.size, self.size), 0)
        x = (self.size - image.width) // 2
        y = (self.size - image.height) // 2
        canvas.paste(image, (x, y))
        return canvas

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        image = self._letterbox(image, False)
        mask = self._letterbox(mask, True)
        x = np.asarray(image, dtype=np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )
        y = np.asarray(mask, dtype=np.int64)
        if y.max(initial=0) > 3:
            raise ValueError(
                f"{mask_path} has class value {int(y.max())}; expected only 0..3."
            )
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    train_ds = SegmentationDataset(args.data, "train", args.size)
    val_ds = SegmentationDataset(args.data, "val", args.size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=2, pin_memory=True)

    model = MPIEUNet(num_classes=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    args.out.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                val_loss += criterion(model(images), masks).item() * images.size(0)
        val_loss /= len(val_ds)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "num_classes": 4,
            "input_size": args.size,
            "class_names": ["background", "panel", "dialogue", "gutter"],
            "epoch": epoch,
            "val_loss": val_loss,
        }
        torch.save(checkpoint, args.out / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(checkpoint, args.out / "best.pt")
        (args.out / "history.json").write_text(json.dumps(history, indent=2))

    print(f"Training complete. Best validation loss: {best_val:.4f}")
    print(f"Best checkpoint: {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
