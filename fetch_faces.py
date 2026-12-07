"""
TreeChoir - step 1b: collect trees that people ALREADY saw faces in.

Sources (open licences only):
  1. iNaturalist projects about faces in nature  -> plants only, with species + GPS
  2. Wikimedia Commons, category "Anthropomorphic pareidolias" (+ subcategories)
     and a file search for faces in trees / bark

  py fetch_faces.py

Output
  data/faces_curated/inat_<photoid>.jpg, commons_<pageid>.jpg
  data/faces_curated_meta.csv
Re-running is safe (already-downloaded files are skipped).
"""
import csv
import os
import re
import time

import requests

HEADERS = {"User-Agent": "TreeChoir student project (UCL Bartlett RC11) - educational use"}
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data", "faces_curated")
META = os.path.join(ROOT, "data", "faces_curated_meta.csv")

INAT_API = "https://api.inaturalist.org/v1"
INAT_PROJECTS = [                      # projects found on the iNaturalist forum
    "human-faces-and-masks-in-nature",
    "faces-on-nature-southern-africa",
    "faces-on-nature-botswana",
]
LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_ROOT_CATS = ["Category:Anthropomorphic pareidolias", "Category:Pareidolias in trees",
                     "Category:Faces in trees", "Category:Tree faces"]
COMMONS_SEARCHES = ["face in tree bark", "tree face pareidolia", "face tree trunk",
                    "pareidolia tree", "face in wood", "tree spirit face bark"]
TREE_WORDS = re.compile(r"tree|bark|trunk|wood|oak|beech|yew|stump|log|burl|olive|"
                        r"plane|birch|willow|baobab|cedar|pine|forest|branch|knot", re.I)

FIELDS = ["file", "source", "source_id", "title", "species", "common_name", "place_guess",
          "lat", "lng", "license", "attribution", "page_url", "image_url"]

_last = [0.0]


def get_json(url, params):
    for attempt in range(4):
        wait = 1.05 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            print(f"   ! request failed ({e}), retrying...")
            time.sleep(3 * (attempt + 1))
    return {}


def download(url, path):
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=40)
            if r.status_code == 200 and r.content:
                with open(path, "wb") as f:
                    f.write(r.content)
                return True
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return False


def strip_html(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


def inat(writer, done):
    n = 0
    for slug in INAT_PROJECTS:
        print(f"[iNaturalist] project {slug}")
        page = 1
        while page <= 20:
            data = get_json(f"{INAT_API}/observations", {
                "project_id": slug, "iconic_taxa": "Plantae", "photos": "true",
                "photo_license": LICENSES, "per_page": 200, "page": page})
            obs_list = data.get("results", [])
            if not obs_list:
                break
            for obs in obs_list:
                taxon = obs.get("taxon") or {}
                lat = lng = ""
                if obs.get("location"):
                    lat, lng = obs["location"].split(",")
                for photo in obs.get("photos", [])[:2]:
                    key = f"inat_{photo['id']}"
                    if key in done or not photo.get("license_code"):
                        continue
                    url = photo["url"].replace("/square.", "/large.")
                    path = os.path.join(OUT, key + ".jpg")
                    if not download(url, path):
                        continue
                    time.sleep(0.25)
                    writer.writerow({
                        "file": os.path.relpath(path, ROOT).replace("\\", "/"),
                        "source": f"inaturalist:{slug}", "source_id": photo["id"],
                        "title": obs.get("description") or "",
                        "species": taxon.get("name", ""),
                        "common_name": taxon.get("preferred_common_name", ""),
                        "place_guess": obs.get("place_guess") or "", "lat": lat, "lng": lng,
                        "license": photo["license_code"], "attribution": photo.get("attribution", ""),
                        "page_url": f"https://www.inaturalist.org/observations/{obs['id']}",
                        "image_url": url})
                    done.add(key)
                    n += 1
            print(f"   page {page}: total {n}")
            page += 1
    return n


def commons_files_in(cat, depth, seen_cats, files):
    if cat in seen_cats or depth < 0:
        return
    seen_cats.add(cat)
    cont = {}
    while True:
        data = get_json(COMMONS_API, {"action": "query", "list": "categorymembers", "cmtitle": cat,
                                      "cmtype": "file|subcat", "cmlimit": 500, "format": "json", **cont})
        for m in data.get("query", {}).get("categorymembers", []):
            if m["ns"] == 14:
                commons_files_in(m["title"], depth - 1, seen_cats, files)
            elif m["ns"] == 6:
                files[m["title"]] = cat
        if "continue" not in data:
            break
        cont = data["continue"]


def commons(writer, done):
    files = {}
    seen = set()
    for cat in COMMONS_ROOT_CATS:
        print(f"[Commons] {cat}")
        commons_files_in(cat, 2, seen, files)
    for q in COMMONS_SEARCHES:
        print(f"[Commons] search: {q}")
        data = get_json(COMMONS_API, {"action": "query", "list": "search", "srsearch": q,
                                      "srnamespace": 6, "srlimit": 100, "format": "json"})
        for s in data.get("query", {}).get("search", []):
            files.setdefault(s["title"], "search:" + q)
    print(f"   {len(files)} candidate files, keeping tree-related ones...")

    n = 0
    titles = list(files)
    for i in range(0, len(titles), 8):             # small batches: long (e.g. Cyrillic) titles made URLs too long
        batch = titles[i:i + 8]
        data = get_json(COMMONS_API, {"action": "query", "titles": "|".join(batch), "prop": "imageinfo|categories",
                                      "iiprop": "url|extmetadata|mime", "iiurlwidth": 1024,
                                      "cllimit": 50, "format": "json"})
        for page in data.get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            if not info.get("mime", "").startswith("image/jpeg"):
                continue
            cats = " ".join(c["title"] for c in page.get("categories", []))
            text = page["title"] + " " + cats + " " + files.get(page["title"], "")
            if not TREE_WORDS.search(text):
                continue
            key = f"commons_{page['pageid']}"
            if key in done:
                continue
            meta = info.get("extmetadata", {})
            url = info.get("thumburl") or info.get("url")
            path = os.path.join(OUT, key + ".jpg")
            if not download(url, path):
                continue
            time.sleep(0.25)
            writer.writerow({
                "file": os.path.relpath(path, ROOT).replace("\\", "/"),
                "source": "wikimedia_commons", "source_id": page["pageid"],
                "title": page["title"].replace("File:", ""), "species": "", "common_name": "",
                "place_guess": "", "lat": meta.get("GPSLatitude", {}).get("value", ""),
                "lng": meta.get("GPSLongitude", {}).get("value", ""),
                "license": meta.get("LicenseShortName", {}).get("value", ""),
                "attribution": strip_html(meta.get("Artist", {}).get("value", "")),
                "page_url": info.get("descriptionurl", ""), "image_url": url})
            done.add(key)
            n += 1
    print(f"   + {n} Commons tree-face photos")
    return n


def main():
    os.makedirs(OUT, exist_ok=True)
    done = set()
    if os.path.exists(META):
        with open(META, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add(os.path.splitext(os.path.basename(row["file"]))[0])
    new = not os.path.exists(META)
    with open(META, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        a = inat(w, done)
        f.flush()
        b = commons(w, done)
    print(f"\nDone. iNaturalist: {a}, Commons: {b}. Folder: {OUT}")


if __name__ == "__main__":
    main()
