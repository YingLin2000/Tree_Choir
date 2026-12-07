"""Example images for section V of the site: baseline | fine-tuned, boxes only, no text.

Scores and IoU are given in the page text instead of inside the picture, so all
examples share one format. Output: web/research/ex_<id>.jpg

    .venv-gpu\\Scripts\\python.exe pareidolia\\examples.py 0022 0019 0032 0018
"""
import json
import os
import sys

import cv2
import numpy as np

import rf_common as rf
from compare_trees import THRESH, human_boxes, read_img

ROOT = rf.ROOT
OUT = os.path.join(ROOT, "web", "research")
HEIGHT = 720


def panel(img, dets, humans):
    p = img.copy()
    h, w = p.shape[:2]
    t = max(2, round(max(h, w) / 300))
    for hb in humans:
        cv2.rectangle(p, tuple(map(int, hb[:2])), tuple(map(int, hb[2:4])), (40, 40, 220), t * 2)
    shown = list(dets[:1])  # only the highest-scoring box, the one the IoU is measured on
    for d in shown:
        a, b = (int(d[0]), int(d[1])), (int(d[2]), int(d[3]))
        cv2.rectangle(p, a, b, (0, 0, 0), t + 2)
        cv2.rectangle(p, a, b, (170, 170, 170) if d[4] < THRESH else (255, 255, 255), t)
    s = HEIGHT / h
    return cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def main(ids):
    import csv
    os.makedirs(OUT, exist_ok=True)
    rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "analysis", "analysis.csv"), encoding="utf-8"))}
    marks = json.load(open(os.path.join(ROOT, "analysis", "human_marks.json")))
    nets = [rf.load_net(rf.PLAIN_WEIGHTS), rf.load_net(rf.PAREIDOLIA_WEIGHTS)]
    for tid in ids:
        img = read_img(os.path.join(ROOT, rows[tid]["file"]))
        h, w = img.shape[:2]
        humans = human_boxes(marks, tid, w, h)
        a, b = (panel(img, rf.detect(n, img), humans) for n in nets)
        gap = np.full((HEIGHT, 12, 3), 247, np.uint8)
        both = np.hstack([a, gap, b])
        cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(os.path.join(OUT, f"ex_{tid}.jpg"))
        print(tid, both.shape)


if __name__ == "__main__":
    main(sys.argv[1:])
