"""
TreeChoir - step 2: ask the machine to look for faces in every tree.

  py analyze_faces.py              # all images (your 50 + iNaturalist + Commons)
  py analyze_faces.py --only-mine  # only data/tree_download (fast test, ~1 min)

For every image it records:
  * STRICT face detector  (OpenCV Haar cascade, normal settings)  -> does a normal machine see a face?
  * GUIDED face detector  (same model, sensitivity turned way up)  -> "teaching it to hallucinate"
  * CLIP face score       ("a face in tree bark" vs "plain tree bark")
  * CLIP apparent age/gender of the face  -> choir voice part (S / A / T / B)
  * CLIP expression       (happy, sad, angry, surprised, sleepy, screaming)
and saves for the interface:
  analysis/faces/<id>.jpg      face crop
  analysis/edges/<id>.png      Canny edge drawing with the face box in orange
  analysis/halftone/<id>.png   halftone thumbnail (interface style)
  analysis/analysis.csv        one row per tree
"""
import argparse
import csv
import glob
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "analysis")
PAPER, INK, SIG = (237, 232, 220), (27, 26, 23), (228, 87, 46)

# ---------------------------------------------------------------- inputs
def collect(only_mine):
    items = []
    meta = {}
    for mf in ("trees_meta.csv", "faces_curated_meta.csv"):
        p = os.path.join(DATA, mf)
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    meta[os.path.normpath(os.path.join(ROOT, row["file"]))] = row
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG")

    def add(folder, source):
        for e in exts:
            for p in glob.glob(os.path.join(DATA, folder, "**", e), recursive=True):
                items.append((os.path.normpath(p), source))

    add("tree_download", "mine (seen by human)")
    if not only_mine:
        add("faces_curated", "curated (seen by human)")
        add("trees", "inaturalist (random tree)")
    seen, uniq = set(), []
    for p, s in items:
        if p.lower() not in seen:
            seen.add(p.lower())
            uniq.append((p, s))
    return uniq, meta


# ---------------------------------------------------------------- face detectors
try:
    HAAR = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
except AttributeError:
    HAAR = None
    print("! OpenCV face detector missing (broken opencv install). Fix with:\n"
          "  py -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless\n"
          "  py -m pip install opencv-python\n  Continuing with CLIP only.")


def haar(gray, neighbors, scale):
    if HAAR is None:
        return []
    h, w = gray.shape
    m = max(40, int(min(h, w) * 0.12))
    boxes = HAAR.detectMultiScale(gray, scaleFactor=scale, minNeighbors=neighbors, minSize=(m, m))
    return [tuple(int(v) for v in b) for b in boxes] if len(boxes) else []


def biggest(boxes):
    return max(boxes, key=lambda b: b[2] * b[3]) if boxes else None


# ---------------------------------------------------------------- CLIP (optional but recommended)
class Clip:
    def __init__(self):
        self.ok = False
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            name = "openai/clip-vit-base-patch32"
            print("Loading CLIP (first time downloads ~600 MB)...")
            self.torch = torch
            self.model = CLIPModel.from_pretrained(name).eval()
            self.proc = CLIPProcessor.from_pretrained(name)
            self.ok = True
        except Exception as e:  # noqa
            print(f"! CLIP not available ({e}). Run: py -m pip install torch transformers\n"
                  "  Continuing with the OpenCV detectors only.")

    def probs(self, img, prompts):
        with self.torch.no_grad():
            inp = self.proc(text=prompts, images=img, return_tensors="pt", padding=True)
            return self.model(**inp).logits_per_image.softmax(dim=1)[0].tolist()


FACE_PROMPTS = ["a photo of a face in the bark of a tree", "a photo of plain tree bark with no face",
                "a photo of a whole tree in a landscape", "a photo of leaves or flowers"]
PERSONA = [("a child", "SOPRANO", "child"), ("a young woman", "SOPRANO", "young woman"),
           ("an old woman", "ALTO", "old woman"), ("a young man", "TENOR", "young man"),
           ("an old man", "BASS", "old man")]
MOODS = ["happy", "sad", "angry", "surprised", "sleepy", "screaming", "calm"]
# tree part -> orchestra section (trees without a face join the orchestra)
PARTS = [("the bark of a tree trunk, close up", "bark", "Percussion (drums, woodblock)"),
         ("green leaves of a tree", "leaves", "Strings (violins, violas)"),
         ("flowers on a tree", "flowers", "Woodwinds (flutes, clarinets)"),
         ("fruits, nuts or seed pods of a tree", "fruit", "Mallets & bells (glockenspiel, marimba)"),
         ("bare branches and twigs of a tree", "branches", "Brass (horns, trumpets)"),
         ("the roots at the base of a tree", "roots", "Low strings (cellos, double basses)"),
         ("a whole tree standing in a landscape", "whole tree", "Organ & harp (the conductor's pad)"),
         ("needles and cones of a conifer", "needles", "Harp & celesta")]


# ---------------------------------------------------------------- drawings
def edges_png(bgr, box, path):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = 600 / max(g.shape)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 3.5), 25, 60)
    img = Image.new("RGB", (g.shape[1], g.shape[0]), PAPER)
    arr = np.array(img)
    arr[e > 0] = INK
    img = Image.fromarray(arr)
    if box:
        x, y, w, h = [int(v * s) for v in box]
        ImageDraw.Draw(img).rectangle((x, y, x + w, y + h), outline=SIG, width=3)
    img.save(path)


def halftone_png(bgr, path, size=520, step=6):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    s = size / max(h, w)
    g = cv2.resize(g, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    H, W = g.shape
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    k, R = math.sqrt(0.5), math.hypot(W, H) / 2 + step
    i = -R
    while i <= R:
        j = -R
        while j <= R:
            x, y = W / 2 + i * k - j * k, H / 2 + i * k + j * k
            if 0 <= x < W and 0 <= y < H:
                r = step * 0.62 * math.sqrt(((255 - g[int(y), int(x)]) / 255) ** 1.15)
                if r > 0.5:
                    d.ellipse((x - r, y - r, x + r, y + r), fill=INK)
            j += step
        i += step
    img.save(path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-mine", action="store_true")
    args = ap.parse_args()
    for sub in ("faces", "edges", "halftone"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    items, meta = collect(args.only_mine)
    print(f"{len(items)} images to analyse")
    clip = Clip()
    rows = []
    for n, (path, source) in enumerate(items, 1):
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        s = 900 / max(bgr.shape[:2])
        if s < 1:
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        strict = haar(gray, 6, 1.1)
        guided = haar(gray, 1, 1.05)          # sensitivity turned up: the machine starts "seeing"
        box = biggest(strict) or biggest(guided)

        tid = f"{n:04d}"
        row = {"id": tid, "file": os.path.relpath(path, ROOT).replace("\\", "/"), "source": source,
               "machine_strict_faces": len(strict), "machine_guided_faces": len(guided),
               "face_box": " ".join(map(str, box)) if box else ""}
        m = meta.get(path, {})
        row.update({k: m.get(k, "") for k in ("species", "common_name", "sound_group", "country_query",
                                                 "place_guess", "lat", "lng", "license", "attribution")})

        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        crop = rgb
        if box:
            x, y, w, h = box
            pad = int(0.25 * max(w, h))
            crop = rgb.crop((max(0, x - pad), max(0, y - pad), x + w + pad, y + h + pad))
            crop.save(os.path.join(OUT, "faces", tid + ".jpg"))
        if clip.ok:
            fp = clip.probs(rgb, FACE_PROMPTS)
            row["clip_face_score"] = round(fp[0], 3)
            pp = clip.probs(crop, [f"a face of {p[0]}" for p in PERSONA])
            best = int(np.argmax(pp))
            row["apparent_persona"] = PERSONA[best][2]
            row["persona_confidence"] = round(pp[best], 3)
            row["voice_part"] = PERSONA[best][1]
            row["_pp"] = pp
            mp = clip.probs(crop, [f"a {m} face" for m in MOODS])
            bm = int(np.argmax(mp))
            row["expression"] = MOODS[bm]
            row["expression_confidence"] = round(mp[bm], 3)
            tp = clip.probs(rgb, [f"a photo of {p[0]}" for p in PARTS])
            bp = int(np.argmax(tp))
            row["tree_part"] = PARTS[bp][1]
            row["part_confidence"] = round(tp[bp], 3)
            # choir if a face was seen (by the guided machine or CLIP), otherwise orchestra
            has_face = bool(strict) or row["clip_face_score"] > 0.5 or source.startswith(("mine", "curated"))
            row["ensemble"] = "choir" if has_face else "orchestra"
            row["instrument"] = row["voice_part"] if has_face else PARTS[bp][2]
        rows.append(row)
        edges_png(bgr, box, os.path.join(OUT, "edges", tid + ".png"))
        halftone_png(bgr, os.path.join(OUT, "halftone", tid + ".png"))
        if n % 25 == 0 or n == len(items):
            print(f"  {n}/{len(items)}")

    # CLIP hears almost everyone as an "old woman". Rebalance the choir: compare each face's
    # persona scores with the average over all faces, so each voice part gets the most typical members.
    pr = [r for r in rows if "_pp" in r]
    if pr:
        mean = np.mean([r["_pp"] for r in pr], axis=0)
        for r in pr:
            rel = np.array(r.pop("_pp")) / mean
            k = int(np.argmax(rel))
            r["voice_part"] = PERSONA[k][1]
            r["voice_reason"] = f"most {PERSONA[k][2]}-like relative to the forest"
            if r.get("ensemble") == "choir":
                r["instrument"] = r["voice_part"]
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(os.path.join(OUT, "analysis.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # summary: human vs machine
    print("\n=== Who sees faces? ===")
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == src]
        st = sum(1 for r in rs if r["machine_strict_faces"])
        gd = sum(1 for r in rs if r["machine_guided_faces"])
        line = f"{src:28s} n={len(rs):4d} | strict machine: {st:4d} | guided machine: {gd:4d}"
        if clip.ok:
            cf = sum(1 for r in rs if r.get("clip_face_score", 0) > 0.5)
            line += f" | CLIP 'face in bark' > 0.5: {cf:4d}"
        print(line)
    if clip.ok:
        print("\n=== The ensemble ===")
        ch = [r for r in rows if r.get("ensemble") == "choir"]
        print(f"Choir: {len(ch)} singers  " + "  ".join(
            f"{v}: {sum(1 for r in ch if r['voice_part'] == v)}" for v in ("SOPRANO", "ALTO", "TENOR", "BASS")))
        orch = [r for r in rows if r.get("ensemble") == "orchestra"]
        for p in PARTS:
            k = sum(1 for r in orch if r["tree_part"] == p[1])
            if k:
                print(f"  {p[2]:42s} <- {p[1]:10s} {k}")
    print(f"\nDone. Results in {OUT}")


if __name__ == "__main__":
    main()
