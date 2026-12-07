"""
TreeChoir - step 1: scrape tree photos from the iNaturalist API.

  py fetch_inat.py              # full run (~2000 photos, ~20-30 min)
  py fetch_inat.py --per 10     # quick test: 10 photos per species

Output
  data/trees/<sound_group>/<species>_<photoid>.jpg
  data/trees_meta.csv           one row per photo (species, country, biome,
                                lat/lng, licence, attribution, url ...)

Re-running is safe: photos already downloaded are skipped.
API etiquette: ~1 request per second, custom User-Agent, open licences only.
"""
import argparse
import csv
import os
import re
import sys
import time

import requests

API = "https://api.inaturalist.org/v1"
HEADERS = {"User-Agent": "TreeChoir student project (UCL Bartlett RC11) - educational use"}
LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"   # open licences only
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "data", "trees")
META = os.path.join(ROOT, "data", "trees_meta.csv")

# (scientific name, country where we look for it, sound group / "orchestra section")
# sound_group decides which tree-sound timbre the tree gets later.
TREES = [
    # --- conifer: wind hiss through needles
    ("Taxus baccata",            "United Kingdom", "conifer"),
    ("Pinus sylvestris",         "Norway",         "conifer"),
    ("Cryptomeria japonica",     "Japan",          "conifer"),
    ("Sequoia sempervirens",     "United States",  "conifer"),
    ("Sequoiadendron giganteum", "United States",  "conifer"),
    ("Cedrus libani",            "Turkey",         "conifer"),
    ("Pinus densiflora",         "South Korea",    "conifer"),
    ("Araucaria araucana",       "Chile",          "conifer"),
    ("Agathis australis",        "New Zealand",    "conifer"),
    # --- temperate broadleaf: leaf rustle
    ("Quercus robur",            "United Kingdom", "broadleaf"),
    ("Fagus sylvatica",          "Germany",        "broadleaf"),
    ("Tilia cordata",            "Poland",         "broadleaf"),
    ("Betula pendula",           "Finland",        "broadleaf"),
    ("Castanea sativa",          "Italy",          "broadleaf"),
    ("Ginkgo biloba",            "China",          "broadleaf"),
    ("Acer palmatum",            "Japan",          "broadleaf"),
    ("Salix babylonica",         "China",          "broadleaf"),
    ("Platanus orientalis",      "Greece",         "broadleaf"),
    # --- mediterranean / dry evergreen: hard, crisp leaves
    ("Olea europaea",            "Greece",         "mediterranean"),
    ("Quercus suber",            "Portugal",       "mediterranean"),
    ("Quercus ilex",             "Spain",          "mediterranean"),
    ("Eucalyptus camaldulensis", "Australia",      "mediterranean"),
    ("Eucalyptus regnans",       "Australia",      "mediterranean"),
    # --- tropical / rainforest: dense, humid canopy
    ("Ficus benghalensis",       "India",          "tropical"),
    ("Ficus religiosa",          "India",          "tropical"),
    ("Ceiba pentandra",          "Mexico",         "tropical"),
    ("Bertholletia excelsa",     "Brazil",         "tropical"),
    ("Tectona grandis",          "Thailand",       "tropical"),
    ("Metrosideros excelsa",     "New Zealand",    "tropical"),
    ("Ficus macrophylla",        "Australia",      "tropical"),
    # --- savanna / desert: sparse, dry, rattling
    ("Adansonia digitata",       "Senegal",        "savanna"),
    ("Adansonia grandidieri",    "Madagascar",     "savanna"),
    ("Vachellia tortilis",       "Kenya",          "savanna"),
    ("Dracaena cinnabari",       "Yemen",          "savanna"),
    ("Juniperus occidentalis",   "United States",  "savanna"),
    # --- palm: big fronds clattering
    ("Cocos nucifera",           "Philippines",    "palm"),
    ("Phoenix dactylifera",      "Egypt",          "palm"),
    ("Washingtonia filifera",    "United States",  "palm"),
    # --- bamboo: creak and knock
    ("Phyllostachys edulis",     "China",          "bamboo"),
    ("Dendrocalamus giganteus",  "Thailand",       "bamboo"),
]

FIELDS = ["file", "photo_id", "observation_id", "species", "common_name", "sound_group",
          "country_query", "place_guess", "lat", "lng", "observed_on", "license",
          "attribution", "observer", "obs_url", "photo_url"]

_last_call = [0.0]


def api_get(path, params, tries=4):
    """GET with ~1 req/s throttle and simple retry/backoff."""
    for attempt in range(tries):
        wait = 1.05 - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            r = requests.get(f"{API}/{path}", params=params, headers=HEADERS, timeout=30)
            if r.status_code == 429:            # too many requests
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            print(f"   ! {path} failed ({e}), retrying...")
            time.sleep(3 * (attempt + 1))
    return {"results": []}


def find_taxon(name):
    res = api_get("taxa", {"q": name, "per_page": 10}).get("results", [])
    for t in res:
        if t.get("name", "").lower() == name.lower():
            return t
    return res[0] if res else None


_place_cache = {}


def find_country(country):
    if country in _place_cache:
        return _place_cache[country]
    res = api_get("places/autocomplete", {"q": country, "per_page": 10}).get("results", [])
    pid = None
    for p in res:
        if p.get("admin_level") == 0:          # admin_level 0 = country
            pid = p["id"]
            break
    if pid is None and res:
        pid = res[0]["id"]
    _place_cache[country] = pid
    return pid


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def download(url, path):
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 200 and r.content:
                with open(path, "wb") as f:
                    f.write(r.content)
                return True
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return False


def load_done():
    done = set()
    if os.path.exists(META):
        with open(META, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add(row["photo_id"])
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=50, help="photos per species (default 50)")
    ap.add_argument("--photos-per-obs", type=int, default=2,
                    help="max photos taken from one observation (more = more trunk shots)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    done = load_done()
    new_file = not os.path.exists(META)
    meta_f = open(META, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(meta_f, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    total_new = 0
    for i, (name, country, group) in enumerate(TREES, 1):
        print(f"[{i}/{len(TREES)}] {name} ({country}, {group})")
        taxon = find_taxon(name)
        if not taxon:
            print("   - taxon not found, skipped")
            continue
        common = taxon.get("preferred_common_name") or ""
        place_id = find_country(country)
        group_dir = os.path.join(OUT_DIR, group)
        os.makedirs(group_dir, exist_ok=True)

        have = sum(1 for f in os.listdir(group_dir) if f.startswith(slug(name) + "_"))
        got = have
        # look in the native country first; if too few photos, widen to the whole world
        scopes = [place_id, None] if place_id else [None]
        for scope in scopes:
            page = 1
            while got < args.per and page <= 10:
                params = {"taxon_id": taxon["id"], "photos": "true", "quality_grade": "research",
                          "photo_license": LICENSES, "per_page": 100, "page": page,
                          "order_by": "votes"}
                if scope:
                    params["place_id"] = scope
                obs_list = api_get("observations", params).get("results", [])
                if not obs_list:
                    break
                for obs in obs_list:
                    lat = lng = ""
                    if obs.get("location"):
                        lat, lng = obs["location"].split(",")
                    for photo in obs.get("photos", [])[: args.photos_per_obs]:
                        if got >= args.per:
                            break
                        pid = str(photo["id"])
                        if pid in done or not photo.get("license_code"):
                            continue
                        url = photo["url"].replace("/square.", "/medium.")
                        fname = f"{slug(name)}_{pid}.jpg"
                        fpath = os.path.join(group_dir, fname)
                        if not download(url, fpath):
                            continue
                        time.sleep(0.25)
                        writer.writerow({
                            "file": os.path.relpath(fpath, ROOT).replace("\\", "/"),
                            "photo_id": pid, "observation_id": obs["id"],
                            "species": name, "common_name": common, "sound_group": group,
                            "country_query": country if scope else "worldwide",
                            "place_guess": obs.get("place_guess") or "",
                            "lat": lat, "lng": lng, "observed_on": obs.get("observed_on") or "",
                            "license": photo["license_code"],
                            "attribution": photo.get("attribution", ""),
                            "observer": (obs.get("user") or {}).get("login", ""),
                            "obs_url": f"https://www.inaturalist.org/observations/{obs['id']}",
                            "photo_url": url,
                        })
                        meta_f.flush()
                        done.add(pid)
                        got += 1
                        total_new += 1
                    if got >= args.per:
                        break
                page += 1
        print(f"   + {got} photos ({got - have} new)")

    meta_f.close()
    print(f"\nDone. {total_new} new photos. Folder: {OUT_DIR}\nMetadata: {META}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run again to continue where it left off.")
        sys.exit(0)
