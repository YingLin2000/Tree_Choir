"""Fine-tune the human-face RetinaFace (ResNet-50) on the Faces in Things dataset.

Faces in Things: Hamilton et al., "Seeing Faces in Things", ECCV 2024
(github.com/mhamilton723/FacesInThings, 4,537 images with human-drawn boxes).
The authors did not release their trained detector, so we train our own.

Only the official train split is used for training; the test split is kept
for evaluate_pareidolia.py. Run with the GPU environment:

    .venv-gpu\\Scripts\\python.exe pareidolia\\train_pareidolia.py
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.utils.data as tud

import rf_common as rf
from data import detection_collate, preproc
from layers.functions.prior_box import PriorBox
from layers.modules import MultiBoxLoss

FIT_DIR = os.path.join(rf.ROOT, "data", "faces_in_things", "FacesInThings")


def load_split(train=True):
    m = pd.read_csv(os.path.join(FIT_DIR, "metadata.csv"))
    m = m[m["train"] == train]
    items = []
    for _, r in m.iterrows():
        boxes = json.loads(r["boxes"])
        if not boxes:
            continue
        items.append((os.path.join(FIT_DIR, "images", r["file"]), boxes))
    return items


class FitDataset(tud.Dataset):
    def __init__(self, items, img_dim):
        self.items = items
        self.preproc = preproc(img_dim, (104, 117, 123))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        img = cv2.imread(path)
        if img is None:  # unreadable file: fall back to another image
            return self[(i + 1) % len(self)]
        h, w = img.shape[:2]
        t = np.zeros((len(boxes), 15), dtype=np.float32)
        for k, (x, y, bw, bh) in enumerate(boxes):
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w - 1, x + bw), min(h - 1, y + bh)
            t[k, :4] = (x1, y1, x2, y2)
            t[k, 4:14] = -1  # no eye/nose/mouth landmarks in this dataset
            t[k, 14] = -1  # -1 = "face without landmarks" in this codebase
        t = t[(t[:, 2] > t[:, 0] + 2) & (t[:, 3] > t[:, 1] + 2)]
        img, target = self.preproc(img, t)
        return torch.from_numpy(img), target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--every", type=int, default=0, help="print every N batches")
    ap.add_argument("--demo", action="store_true",
                    help="for filming: prints every 10 batches and writes weights/demo.pth and train_log_demo.csv, "
                         "so the real weights and log are never overwritten")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "Use .venv-gpu (CUDA torch) for training"
    torch.backends.cudnn.benchmark = True
    os.makedirs(os.path.dirname(rf.PAREIDOLIA_WEIGHTS), exist_ok=True)

    net = rf.load_net(rf.PLAIN_WEIGHTS, train=True)
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    criterion = MultiBoxLoss(2, 0.35, True, 0, True, 7, 0.35, False)
    cfg = dict(rf.CFG, image_size=args.img)
    with torch.no_grad():
        priors = PriorBox(cfg, image_size=(args.img, args.img)).forward().cuda()

    ds = FitDataset(load_split(True), args.img)
    loader = tud.DataLoader(ds, args.batch, shuffle=True, num_workers=args.workers,
                            collate_fn=detection_collate, drop_last=True,
                            persistent_workers=args.workers > 0)
    steps = len(loader)
    decay = (int(args.epochs * 0.7), int(args.epochs * 0.9))
    print(f"train images: {len(ds)}  batches/epoch: {steps}  epochs: {args.epochs}", flush=True)

    out_w = os.path.join(os.path.dirname(rf.PAREIDOLIA_WEIGHTS), "demo.pth") if args.demo else rf.PAREIDOLIA_WEIGHTS
    every = args.every or (10 if args.demo else 50)
    log = open(os.path.join(rf.ROOT, "pareidolia", "train_log_demo.csv" if args.demo else "train_log.csv"), "w")
    log.write("epoch,loc_loss,class_loss,seconds\n")
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        lr = args.lr * (0.1 ** sum(ep > d for d in decay))
        for g in opt.param_groups:
            g["lr"] = lr
        t0, sl, sc = time.time(), 0.0, 0.0
        for it, (imgs, targets) in enumerate(loader, 1):
            imgs = imgs.cuda(non_blocking=True)
            targets = [a.cuda() for a in targets]
            out = net(imgs)
            loss_l, loss_c, _ = criterion(out, priors, targets)
            loss = cfg["loc_weight"] * loss_l + loss_c
            opt.zero_grad()
            loss.backward()
            opt.step()
            sl += loss_l.item()
            sc += loss_c.item()
            if it % every == 0:
                print(f"  epoch {ep} batch {it}/{steps} loc {sl/it:.3f} class {sc/it:.3f}", flush=True)
        dt = time.time() - t0
        print(f"epoch {ep}/{args.epochs} lr {lr:g} loc {sl/steps:.3f} class {sc/steps:.3f} "
              f"{dt:.0f}s (total {(time.time()-t_start)/60:.1f} min)", flush=True)
        log.write(f"{ep},{sl/steps:.4f},{sc/steps:.4f},{dt:.0f}\n")
        log.flush()
        torch.save(net.state_dict(), out_w)  # save every epoch
    print("saved", out_w)


if __name__ == "__main__":
    main()
