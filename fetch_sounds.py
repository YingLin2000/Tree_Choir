"""
TreeChoir - step 3: collect the sounds each part of a tree makes.

Every orchestra section (= tree part) and every forest type gets its own sounds.
Sources (open licences only):
  * Freesound  - the biggest library of field recordings. Needs a free API key:
      1. make an account at https://freesound.org
      2. get a key at https://freesound.org/apiv2/apply  (the "Client secret/Api key")
      3. run:  py fetch_sounds.py --key YOUR_KEY
  * Wikimedia Commons - used always, no key needed (fewer sounds)

  py fetch_sounds.py                 # Commons only
  py fetch_sounds.py --key ABC123    # Commons + Freesound (recommended)

Output
  data/sounds/<group>/<source>_<id>.<ext>
  data/sounds_meta.csv
Re-running is safe (already-downloaded files are skipped).
"""
import argparse
import csv
import os
import re
import time

import requests

HEADERS = {"User-Agent": "TreeChoir student project (UCL Bartlett RC11) - educational use"}
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data", "sounds")
META = os.path.join(ROOT, "data", "sounds_meta.csv")

# group -> (what it is in the ensemble, search queries)
GROUPS = {
    # ---- tree parts = orchestra sections
    "leaves":     ("Strings",       ["leaves rustling wind", "rustling leaves tree", "aspen leaves wind", "poplar leaves wind"]),
    "branches":   ("Brass",         ["tree creaking", "creaking branches wind", "old tree creak", "branch creak"]),
    "bark":       ("Percussion",    ["woodpecker drumming", "knocking on tree trunk", "tapping tree bark", "woodpecker"]),
    "fruit":      ("Mallets & bells", ["acorns falling", "falling nuts tree", "seed pods rattle", "pine cones falling"]),
    "flowers":    ("Woodwinds",     ["bees buzzing blossom", "bees in flowering tree", "bumblebee flowers"]),
    "roots":      ("Low strings",   ["tree contact microphone", "inside tree trunk recording", "tree hydrophone sap", "tree vibration contact mic"]),
    "whole_tree": ("Organ & harp",  ["wind in trees", "wind through forest", "storm wind trees"]),
    "needles":    ("Harp & celesta", ["wind through pine trees", "pine forest wind", "conifer wind"]),
    # ---- forest types = the timbre of each choir section
    "conifer":       ("Choir timbre", ["pine forest ambience", "spruce forest wind"]),
    "broadleaf":     ("Choir timbre", ["oak forest ambience", "beech forest wind"]),
    "mediterranean": ("Choir timbre", ["olive grove wind", "eucalyptus wind"]),
    "tropical":      ("Choir timbre", ["rainforest canopy", "tropical forest ambience"]),
    "savanna":       ("Choir timbre", ["savanna wind", "acacia wind dry"]),
    "palm":          ("Choir timbre", ["palm leaves wind", "palm trees wind beach"]),
    "bamboo":        ("Choir timbre", ["bamboo forest wind", "bamboo creaking"]),
}

FIELDS = ["file", "group", "ensemble_role", "source", "source_id", "title", "duration_s",
          "license", "author", "page_url", "query"]
_last = [0.0]


def get(url, params=None, tries=2, raw=False):
    for attempt in range(tries):
        wait = 1.05 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            r.raise_for_status()
            return r if raw else r.json()
        except requests.RequestException as e:
            print(f"   ! request failed ({str(e)[:120]}), retrying...")
            time.sleep(3 * (attempt + 1))
    return None


def save(url, path, params=None):
    r = get(url, params=params, raw=True)
    if r is not None and r.content:
        with open(path, "wb") as f:
            f.write(r.content)
        return True
    return False


def strip_html(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


# ---------------------------------------------------------------- Freesound
def freesound(key, group, role, queries, per_query, writer, done):
    n = 0
    for q in queries:
        data = get("https://freesound.org/apiv2/search/text/", {
            "query": q, "token": key, "page_size": per_query,
            "filter": 'duration:[4 TO 120] license:("Creative Commons 0" OR "Attribution" OR "Attribution NonCommercial")',
            "fields": "id,name,previews,license,username,duration,url"})
        for s in (data or {}).get("results", []):
            k = f"freesound_{s['id']}"
            if k in done:
                continue
            path = os.path.join(OUT, group, k + ".mp3")
            if not save(s["previews"]["preview-hq-mp3"], path, {"token": key}):
                continue
            writer.writerow({"file": os.path.relpath(path, ROOT).replace("\\", "/"), "group": group,
                             "ensemble_role": role, "source": "freesound", "source_id": s["id"],
                             "title": s["name"], "duration_s": round(s.get("duration", 0), 1),
                             "license": s["license"], "author": s["username"], "page_url": s["url"], "query": q})
            done.add(k)
            n += 1
            print(f"   freesound: {s['name'][:60]}")
    return n


# ---------------------------------------------------------------- Wikimedia Commons
def commons(group, role, queries, per_query, writer, done):
    n = 0
    api = "https://commons.wikimedia.org/w/api.php"
    for q in queries:
        data = get(api, {"action": "query", "list": "search", "srsearch": f"{q} filetype:audio",
                         "srnamespace": 6, "srlimit": per_query, "format": "json"})
        titles = [s["title"] for s in (data or {}).get("query", {}).get("search", [])]
        for i in range(0, len(titles), 8):
            info = get(api, {"action": "query", "titles": "|".join(titles[i:i + 8]), "prop": "imageinfo",
                             "iiprop": "url|extmetadata|mime|size", "format": "json"})
            for page in (info or {}).get("query", {}).get("pages", {}).values():
                ii = (page.get("imageinfo") or [{}])[0]
                if not ii.get("mime", "").startswith(("audio/", "application/ogg")):
                    continue
                if ii.get("size", 0) > 8_000_000:          # long field recordings are huge and slow - skip
                    continue
                k = f"commons_{page['pageid']}"
                if k in done:
                    continue
                ext = os.path.splitext(ii["url"])[1].lower() or ".ogg"
                path = os.path.join(OUT, group, k + ext)
                if not save(ii["url"], path):
                    continue
                meta = ii.get("extmetadata", {})
                writer.writerow({"file": os.path.relpath(path, ROOT).replace("\\", "/"), "group": group,
                                 "ensemble_role": role, "source": "wikimedia_commons", "source_id": page["pageid"],
                                 "title": page["title"].replace("File:", ""), "duration_s": "",
                                 "license": meta.get("LicenseShortName", {}).get("value", ""),
                                 "author": strip_html(meta.get("Artist", {}).get("value", "")),
                                 "page_url": ii.get("descriptionurl", ""), "query": q})
                done.add(k)
                n += 1
                print(f"   commons: {page['title'][5:65]}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("FREESOUND_KEY", ""), help="Freesound API key")
    ap.add_argument("--per-query", type=int, default=8, help="sounds per search query (default 8)")
    args = ap.parse_args()
    kf = os.path.join(ROOT, "freesound_key.txt")          # or keep the key in this file (one line)
    if not args.key and os.path.exists(kf):
        args.key = open(kf, encoding="utf-8").read().strip()

    done = set()
    if os.path.exists(META):
        with open(META, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add(os.path.splitext(os.path.basename(row["file"]))[0])
    new = not os.path.exists(META)
    os.makedirs(OUT, exist_ok=True)
    total = 0
    with open(META, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for group, (role, queries) in GROUPS.items():
            os.makedirs(os.path.join(OUT, group), exist_ok=True)
            print(f"[{group}] ({role})")
            b = freesound(args.key, group, role, queries, args.per_query, w, done) if args.key else 0
            f.flush()
            a = commons(group, role, queries, max(3, args.per_query // 2), w, done)
            f.flush()
            print(f"   + Commons {a}, Freesound {b}")
            total += a + b
    print(f"\nDone. {total} new sounds in {OUT}")
    if not args.key:
        print("Tip: add a Freesound key (--key ...) for many more sounds.")


if __name__ == "__main__":
    main()
