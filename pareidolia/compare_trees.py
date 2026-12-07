"""Run the ordinary face detector and the pareidolia detector on the 50 manually
collected face trees, draw the boxes, and write a comparison table.

Outputs
  analysis/pareidolia/<id>.jpg         two panels: ordinary model | pareidolia model
                                       red = box drawn by a person, white = machine box
  analysis/pareidolia_compare.csv      one row per tree
  analysis/pareidolia/compare.html     the table with pictures

Columns also bring in what the project already had: the Haar detector (strict/guided),
CLIP's face score, and the visitors' yes/no votes.

    .venv-gpu\\Scripts\\python.exe pareidolia\\compare_trees.py
"""
import csv
import html
import json
import os

import cv2
import numpy as np

import rf_common as rf

ROOT = rf.ROOT
OUT = os.path.join(ROOT, "analysis", "pareidolia")
THRESH = 0.5  # a box counts as "a face" from this score


def read_img(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


FRAME = 5 / 6  # the site draws marks on a 5:6 frame that shows the photo with object-fit: cover


def human_boxes(marks, tid, w, h):
    """Marks are stored as fractions of the cropped 5:6 frame; convert them to photo pixels."""
    a = w / h
    if a > FRAME:   # photo wider than the frame: left and right are cut off
        fx, fy = FRAME / a, 1.0
    else:           # photo taller: top and bottom are cut off
        fx, fy = 1.0, a / FRAME
    ox, oy = (1 - fx) / 2, (1 - fy) / 2
    out = []
    for x, y, bw, bh in marks.get(tid, []):
        x1, y1 = (ox + x * fx) * w, (oy + y * fy) * h
        out.append([x1, y1, x1 + bw * fx * w, y1 + bh * fy * h])
    return out


def haar_box(row, w, h):
    if not row["face_box"]:
        return None
    x, y, bw, bh = map(float, row["face_box"].split())
    s = min(1.0, 900 / max(w, h))  # analyze_faces.py worked on a copy resized to 900 px
    return [x / s, y / s, (x + bw) / s, (y + bh) / s]


def best_iou(box, humans):
    return max((rf.iou(box, hb) for hb in humans), default=None) if box is not None else None


def draw_panel(img, dets, humans, title):
    p = img.copy()
    h, w = p.shape[:2]
    t = max(2, round(max(h, w) / 300))
    for hb in humans:
        cv2.rectangle(p, tuple(map(int, hb[:2])), tuple(map(int, hb[2:4])), (40, 40, 220), t * 2)
    shown = [d for d in dets if d[4] >= THRESH] or list(dets[:1])  # always show the best guess
    for d in shown:
        a, b = (int(d[0]), int(d[1])), (int(d[2]), int(d[3]))
        weak = d[4] < THRESH
        cv2.rectangle(p, a, b, (0, 0, 0), t + 2)
        cv2.rectangle(p, a, b, (170, 170, 170) if weak else (255, 255, 255), t)
        label = f"{d[4]:.2f}" + (" (below 0.5)" if weak else "")
        fs = max(0.6, max(h, w) / 900)
        cv2.putText(p, label, (a[0] + 4, max(a[1] - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), t + 3)
        cv2.putText(p, label, (a[0] + 4, max(a[1] - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t)
    bar = np.full((max(40, h // 12), w, 3), 255, np.uint8)
    cv2.putText(bar, title, (10, int(bar.shape[0] * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                bar.shape[0] / 60, (0, 0, 0), max(1, t // 2 + 1))
    return np.vstack([bar, p])


def summarise(dets, humans):
    top = float(dets[0][4]) if len(dets) else 0.0
    n = int((dets[:, 4] >= THRESH).sum()) if len(dets) else 0
    box = dets[0][:4] if len(dets) else None
    return top, n, best_iou(box, humans)


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(ROOT, "analysis", "analysis.csv"), encoding="utf-8") as f:
        trees = [r for r in csv.DictReader(f) if r["source"].startswith("mine")]
    import app_names
    names = app_names.pal_names()
    marks = json.load(open(os.path.join(ROOT, "analysis", "human_marks.json")))
    votes = json.load(open(os.path.join(ROOT, "analysis", "votes.json")))

    models = [("ordinary face model", rf.load_net(rf.PLAIN_WEIGHTS))]
    if os.path.exists(rf.PAREIDOLIA_WEIGHTS):
        models.append(("pareidolia model", rf.load_net(rf.PAREIDOLIA_WEIGHTS)))
    else:
        print("No fine-tuned weights yet: running the ordinary model only")

    rows = []
    for i, r in enumerate(trees):
        img = read_img(os.path.join(ROOT, r["file"]))
        h, w = img.shape[:2]
        humans = human_boxes(marks, r["id"], w, h)
        v = votes.get(r["id"], {"yes": 0, "no": 0})
        hb = haar_box(r, w, h)
        row = {"id": r["id"], "name": names[i % len(names)],
               "human_box": "yes" if humans else "",
               "votes_yes": v["yes"], "votes_no": v["no"],
               "haar_strict_faces": r["machine_strict_faces"],
               "haar_guided_faces": r["machine_guided_faces"],
               "haar_iou_with_human": "" if not humans or hb is None else f"{best_iou(hb, humans):.2f}",
               "clip_face_score": r["clip_face_score"]}
        panels = []
        for label, net in models:
            dets = rf.detect(net, img)
            top, n, io = summarise(dets, humans)
            key = "plain" if label.startswith("ordinary") else "pareidolia"
            row[f"{key}_top_score"] = f"{top:.3f}"
            row[f"{key}_found"] = "yes" if top >= THRESH else "no"
            row[f"{key}_faces"] = n
            row[f"{key}_iou_with_human"] = "" if io is None or not humans else f"{io:.2f}"
            panels.append(draw_panel(img, dets, humans, f"{label}  -  best score {top:.2f}"))
        both = np.hstack(panels)
        s = min(1.0, 1800 / both.shape[1])
        both = cv2.resize(both, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(os.path.join(OUT, f"{r['id']}.jpg"))
        rows.append(row)
        print(r["id"], row["name"], {k: v for k, v in row.items() if "score" in k or "found" in k})

    fields = list(rows[0].keys())
    with open(os.path.join(ROOT, "analysis", "pareidolia_compare.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fields)
        wr.writeheader()
        wr.writerows(rows)
    summary = write_summary(rows)
    write_html(rows, fields, summary)


def write_summary(rows):
    n = len(rows)
    lines = []

    def pct(k, val="yes"):
        c = sum(1 for r in rows if r.get(k) == val)
        return f"{c}/{n} ({100*c/n:.0f}%)"

    lines.append(f"Trees: {n} (manually collected, all seen as faces by a person)")
    lines.append(f"Haar strict found a face: {sum(1 for r in rows if int(r['haar_strict_faces'])>0)}/{n}")
    lines.append(f"Haar guided found a face: {sum(1 for r in rows if int(r['haar_guided_faces'])>0)}/{n}"
                 f" (average {np.mean([int(r['haar_guided_faces']) for r in rows]):.1f} boxes per tree)")
    lines.append(f"CLIP face score > 0.5: {sum(1 for r in rows if float(r['clip_face_score'])>0.5)}/{n}")
    for key, label in (("plain", "Ordinary face model (RetinaFace)"), ("pareidolia", "Pareidolia model (fine-tuned)")):
        if f"{key}_found" in rows[0]:
            lines.append(f"{label} found a face (score >= {THRESH}): {pct(key + '_found')},"
                         f" average best score {np.mean([float(r[key + '_top_score']) for r in rows]):.2f}")
    marked = [r for r in rows if r["human_box"]]
    if marked:
        lines.append(f"Box agreement with the box a person drew (IoU, {len(marked)} trees; 0.5 or more = same place):")
        for key, label in (("haar", "Haar"), ("plain", "Ordinary"), ("pareidolia", "Pareidolia")):
            vals = [float(r[f"{key}_iou_with_human"]) for r in marked if r.get(f"{key}_iou_with_human")]
            if vals:
                lines.append(f"  {label}: average {np.mean(vals):.2f}, same place in {sum(v>=0.5 for v in vals)}/{len(marked)}")
    text = "\n".join(lines)
    print("\n" + text)
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write(text + "\n")
    return text


def write_html(rows, fields, summary):
    head = "".join(f"<th>{html.escape(f)}</th>" for f in fields)
    body = ""
    for r in rows:
        cells = "".join(f"<td>{html.escape(str(r[f]))}</td>" for f in fields)
        body += f"<tr>{cells}<td><a href='{r['id']}.jpg'><img src='{r['id']}.jpg' height='120'></a></td></tr>\n"
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Face detectors on 50 face trees</title>
<style>body{{font:14px Georgia,serif;margin:24px;color:#111}} table{{border-collapse:collapse}}
td,th{{border:1px solid #111;padding:3px 6px;text-align:center}} th{{background:#111;color:#fff;font-weight:normal}}
pre{{background:#f4f1ea;padding:12px}} .r{{color:#c00}}</style></head><body>
<h1>Two face detectors on 50 face trees</h1>
<p><span class="r">Red box</span> = the face a person drew. White box = machine, with its score (0 to 1).
Grey box = the machine's best guess, below 0.5.</p>
<pre>{html.escape(summary)}</pre>
<table><tr>{head}<th>picture</th></tr>{body}</table></body></html>"""
    open(os.path.join(OUT, "compare.html"), "w", encoding="utf-8").write(page)


if __name__ == "__main__":
    main()
