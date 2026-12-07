"""Turn the detector scores into the numbers the site and working log use.

Groups
  mine      the 50 manually collected face trees (a person saw a face in every one)
  web       Wikimedia Commons "face in a tree" photos shown on the site (someone uploaded them as faces)
  control   iNaturalist trees people voted "no face" on
  inat      every iNaturalist tree shown on the site (ordinary tree photos; almost none have faces)

Output: analysis/pareidolia/results.json and results.txt

    py pareidolia\\summarise.py      (needs the site running for the list of shown trees)
"""
import csv
import json
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "analysis")
THRESHOLDS = [0.3, 0.5, 0.7, 0.9]


def main():
    rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(A, "analysis.csv"), encoding="utf-8"))}
    sc = {r["id"]: r for r in csv.DictReader(open(os.path.join(A, "detector_scores.csv"), encoding="utf-8"))}
    votes = json.load(open(os.path.join(A, "votes.json")))
    with urllib.request.urlopen("http://127.0.0.1:5050/api/trees", timeout=20) as r:
        shown = {t["id"] for t in json.load(r)["trees"]}

    def ids(cond):
        return [i for i in rows if i in shown and i in sc and cond(rows[i])]

    groups = {
        "mine": ids(lambda r: r["source"].startswith("mine")),
        "web": ids(lambda r: r["source"].startswith("curated")),
        "control": [i for i in ids(lambda r: r["source"].startswith("inaturalist"))
                    if votes.get(i, {}).get("no", 0) > votes.get(i, {}).get("yes", 0)],
        "inat": ids(lambda r: r["source"].startswith("inaturalist")),
    }
    score = {"clip": lambda i: float(rows[i]["clip_face_score"] or 0),
             "plain": lambda i: float(sc[i]["plain_score"] or 0),
             "pareidolia": lambda i: float(sc[i]["pareidolia_score"] or 0)}
    out = {"groups": {g: len(v) for g, v in groups.items()}, "rates": {}}
    lines = []
    for g, members in groups.items():
        for m, f in score.items():
            for t in THRESHOLDS:
                n = sum(1 for i in members if f(i) >= t)
                out["rates"][f"{g}|{m}|{t}"] = [n, len(members)]
    # who sings: with each model deciding at 0.5, how many trees of each group would be in the choir
    for m in score:
        lines.append(f"{m:>10} at 0.5: " + ", ".join(
            f"{g} {out['rates'][f'{g}|{m}|0.5'][0]}/{len(groups[g])}" for g in groups))
    lines.append("")
    lines.append("Threshold sweep, pareidolia model (faces found in face trees vs. no-face trees):")
    for t in THRESHOLDS:
        a, b, c = (out["rates"][f"{g}|pareidolia|{t}"] for g in ("mine", "control", "inat"))
        lines.append(f"  {t}: mine {a[0]}/{a[1]}, control {b[0]}/{b[1]}, all iNaturalist {c[0]}/{c[1]}")
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.join(A, "pareidolia"), exist_ok=True)
    json.dump(out, open(os.path.join(A, "pareidolia", "results.json"), "w"), indent=1)
    open(os.path.join(A, "pareidolia", "results.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
