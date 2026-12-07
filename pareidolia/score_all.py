"""Score every tree in analysis/analysis.csv with both face detectors.

Output: analysis/detector_scores.csv
  id, plain_score, pareidolia_score  best face score of each model (0-1)
  plain_box, pareidolia_box          its best box as x y w h, as fractions of the picture

Used by the Blender threshold scene and the research section of the site.

    .venv-gpu\\Scripts\\python.exe pareidolia\\score_all.py
"""
import csv
import os

import cv2
import numpy as np

import rf_common as rf


def main():
    with open(os.path.join(rf.ROOT, "analysis", "analysis.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nets = {"plain": rf.load_net(rf.PLAIN_WEIGHTS), "pareidolia": rf.load_net(rf.PAREIDOLIA_WEIGHTS)}
    out = []
    for i, r in enumerate(rows, 1):
        img = cv2.imdecode(np.fromfile(os.path.join(rf.ROOT, r["file"]), dtype=np.uint8), cv2.IMREAD_COLOR)
        rec = {"id": r["id"]}
        for key, net in nets.items():
            if img is None:
                rec[f"{key}_score"], rec[f"{key}_box"] = "", ""
                continue
            h, w = img.shape[:2]
            d = rf.detect(net, img)
            if len(d):
                x1, y1, x2, y2, s = d[0]
                rec[f"{key}_score"] = f"{s:.4f}"
                rec[f"{key}_box"] = f"{x1/w:.4f} {y1/h:.4f} {(x2-x1)/w:.4f} {(y2-y1)/h:.4f}"
            else:
                rec[f"{key}_score"], rec[f"{key}_box"] = "0", ""
        out.append(rec)
        if i % 100 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    path = os.path.join(rf.ROOT, "analysis", "detector_scores.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(out[0].keys()))
        wr.writeheader()
        wr.writerows(out)
    print("wrote", path, len(out))


if __name__ == "__main__":
    main()
