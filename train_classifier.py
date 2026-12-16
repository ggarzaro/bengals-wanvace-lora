"""
Fine-tune a Vision Transformer to recognise the 12 cat breeds in Oxford-IIIT Pet.
It is the main evaluation metric: "what % of the generated cats does it call Bengal?"

Transfer learning, HW5-style: start from an ImageNet-pretrained ViT-B/16
(google/vit-base-patch16-224), replace the 1000-class head with a 12-class head,
fine-tune everything for a few epochs on the official trainval split, report
accuracy on the official test split.

  python train_classifier.py                       # ~10-20 min on an M3 Max
  -> outputs/classifier/  (model, test_report.txt, confusion.csv, per_class.csv)
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification

from make_dataset import pick_device

PETS = Path("data/oxford-iiit-pet")


def breed_of(name):
    return name.rsplit("_", 1)[0]            # "British_Shorthair_12" -> "British_Shorthair"


def read_split(file):
    """Cat rows only (species 1) of an Oxford split file: 'Name CLASS SPECIES BREED'."""
    rows = []
    for line in (PETS / "annotations" / file).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, species, _ = line.split()
        if species == "1":
            rows.append(name)
    return rows


class Cats(Dataset):
    def __init__(self, names, classes, tf):
        self.items = [(PETS / "images" / f"{n}.jpg", classes.index(breed_of(n))) for n in names]
        self.items = [(p, y) for p, y in self.items if p.exists()]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def transforms_for(processor, train):
    norm = transforms.Normalize(processor.image_mean, processor.image_std)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.1),
            transforms.ToTensor(), norm])
    return transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), norm])


@torch.no_grad()
def evaluate(model, loader, device, n_classes):
    model.eval()
    conf = np.zeros((n_classes, n_classes), dtype=int)       # rows = true, cols = predicted
    for x, y in loader:
        pred = model(pixel_values=x.to(device)).logits.argmax(-1).cpu()
        for t, p in zip(y.tolist(), pred.tolist()):
            conf[t, p] += 1
    return conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/vit-base-patch16-224")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="outputs/classifier")
    args = ap.parse_args()
    torch.manual_seed(0); random.seed(0)
    device = pick_device()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    train_names, test_names = read_split("trainval.txt"), read_split("test.txt")
    classes = sorted({breed_of(n) for n in train_names})
    print(f"{len(classes)} breeds, {len(train_names)} train / {len(test_names)} test images, device={device}")

    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForImageClassification.from_pretrained(
        args.model, num_labels=len(classes), ignore_mismatched_sizes=True,   # new 12-class head
        id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)},
    ).to(device)

    train_dl = DataLoader(Cats(train_names, classes, transforms_for(processor, True)), batch_size=args.batch, shuffle=True)
    test_dl = DataLoader(Cats(test_names, classes, transforms_for(processor, False)), batch_size=64)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_dl))

    for epoch in range(args.epochs):
        model.train()
        total, n = 0.0, 0
        for step, (x, y) in enumerate(train_dl):
            loss = torch.nn.functional.cross_entropy(model(pixel_values=x.to(device)).logits, y.to(device),
                                                     label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(y); n += len(y)
            if step % 10 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_dl)} loss {loss.item():.3f}")
        conf = evaluate(model, test_dl, device, len(classes))
        print(f"epoch {epoch}: train loss {total / n:.3f}  test acc {conf.trace() / conf.sum():.3f}")

    model.save_pretrained(out); processor.save_pretrained(out)

    # ---- report ----
    acc = conf.trace() / conf.sum()
    b = classes.index("Bengal")
    prec = conf[b, b] / max(conf[:, b].sum(), 1)
    rec = conf[b, b] / max(conf[b, :].sum(), 1)
    with open(out / "confusion.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["true \\ predicted"] + classes)
        for i, c in enumerate(classes):
            w.writerow([c] + conf[i].tolist())
    with open(out / "per_class.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["breed", "test_images", "accuracy"])
        for i, c in enumerate(classes):
            w.writerow([c, conf[i].sum(), round(conf[i, i] / max(conf[i].sum(), 1), 3)])
    report = (f"Test accuracy (12 cat breeds): {acc:.3f} on {conf.sum()} images\n"
              f"Bengal precision: {prec:.3f}   Bengal recall: {rec:.3f}\n"
              f"Most common confusions for true Bengals: "
              + ", ".join(f"{classes[j]}={conf[b, j]}" for j in np.argsort(-conf[b])[:4] if j != b) + "\n")
    (out / "test_report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
