"""Check both detectors on the Faces in Things TEST split (never used in training).

For each image: a person's face box counts as found if the model has a box with
score >= 0.5 that overlaps it (IoU >= 0.5). Also counts boxes that match nothing.

    .venv-gpu\\Scripts\\python.exe pareidolia\\evaluate_fit.py
"""
import json
import os

import cv2
import numpy as np
import pandas as pd

import rf_common as rf

FIT_DIR = os.path.join(rf.ROOT, "data", "faces_in_things", "FacesInThings")
THRESH, IOU = 0.5, 0.5


def evaluate(net, items):
    found = total = extra = boxes_out = 0
    for path, gts in items:
        img = cv2.imread(path)
        if img is None:
            continue
        dets = rf.detect(net, img)
        dets = dets[dets[:, 4] >= THRESH]
        boxes_out += len(dets)
        used = set()
        for g in gts:
            total += 1
            best, bi = 0, -1
            for j, d in enumerate(dets):
                if j in used:
                    continue
                v = rf.iou(d[:4], g)
                if v > best:
                    best, bi = v, j
            if best >= IOU:
                found += 1
                used.add(bi)
        extra += len(dets) - len(used)
    return found, total, extra, boxes_out


def main():
    m = pd.read_csv(os.path.join(FIT_DIR, "metadata.csv"))
    m = m[m["train"] == False]  # noqa: E712
    items = [(os.path.join(FIT_DIR, "images", r["file"]),
              [[x, y, x + w, y + h] for x, y, w, h in json.loads(r["boxes"])]) for _, r in m.iterrows()]
    lines = [f"Faces in Things test split: {len(items)} images (not used for training)"]
    for label, path in (("Ordinary face model", rf.PLAIN_WEIGHTS), ("Pareidolia model", rf.PAREIDOLIA_WEIGHTS)):
        if not os.path.exists(path):
            continue
        f, t, e, n = evaluate(rf.load_net(path), items)
        prec = (n - e) / n if n else 0
        lines.append(f"{label}: found {f}/{t} faces ({100*f/t:.0f}%); "
                     f"{e} of its {n} boxes matched no face (precision {100*prec:.0f}%)")
        print(lines[-1], flush=True)
    text = "\n".join(lines)
    os.makedirs(os.path.join(rf.ROOT, "analysis", "pareidolia"), exist_ok=True)
    open(os.path.join(rf.ROOT, "analysis", "pareidolia", "test_split.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
