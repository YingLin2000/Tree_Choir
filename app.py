"""
TreeChoir - the interface.

  py app.py          then open http://127.0.0.1:5050

Reads analysis/analysis.csv (from analyze_faces.py) and data/sounds_meta.csv (from fetch_sounds.py).
  /api/trees    all trees with the machine's readings
  /api/search   word search across every tree (CLIP text->image; keyword fallback)
  /api/sounds   sounds per tree part / forest type
  /api/pair     finds the visitor's face in one camera frame, CLIP picks the most similar tree face (nothing is stored)
  /api/story    local agent (Ollama) writes the tree's story / lyric
  /api/blender  builds the ensemble in Blender through the Blender MCP add-on (port 9876)
"""
import base64
import csv
import io
import json
import os
import random
import re
import socket
import threading

import sys
import traceback

_LOG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "interface_log.txt"), "w", encoding="utf-8")


class _Tee:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def write(self, x):
        for s in (self.a, self.b):
            try:
                s.write(x)
                s.flush()
            except Exception:
                pass

    def flush(self):
        pass


sys.stdout = _Tee(sys.__stdout__, _LOG)
sys.stderr = _Tee(sys.__stderr__, _LOG)
sys.excepthook = lambda *a: traceback.print_exception(*a)

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

ROOT = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(ROOT, "analysis")
OLLAMA_MODEL = os.environ.get("TREECHOIR_MODEL", "llama3.2")
BLENDER_PORT = int(os.environ.get("BLENDER_PORT", "9876"))
BLENDER_HOST = "localhost"     # same as the add-on's Host setting; tries IPv6 (::1) and IPv4 (127.0.0.1)

app = Flask(__name__, static_folder=None)

PART_TO_SOUND = {"leaves": "leaves", "branches": "branches", "bark": "bark", "fruit": "fruit",
                 "flowers": "flowers", "roots": "roots", "whole tree": "whole_tree", "needles": "needles"}
INSTRUMENT = {"leaves": "Strings (violins, violas)", "branches": "Brass (horns, trumpets)", "bark": "Percussion (drums, woodblock)",
              "fruit": "Mallets & bells (glockenspiel, marimba)", "flowers": "Woodwinds (flutes, clarinets)",
              "roots": "Low strings (cellos, double basses)", "whole tree": "Organ & harp", "needles": "Harp & celesta"}
MOODS = ["happy", "sad", "angry", "surprised", "sleepy", "screaming", "calm"]


# ------------------------------------------------------------------ data
SOUND_FIELDS = ["file", "group", "ensemble_role", "source", "source_id", "title", "duration_s",
                "license", "author", "page_url", "query"]


def load_csv(path, fields=None):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        first = f.readline()
        f.seek(0)
        # a csv whose header line went missing (e.g. a download stopped half way): use known field names
        if fields and not first.startswith(fields[0] + ","):
            return [r for r in csv.DictReader(f, fieldnames=fields) if r.get("file")]
        return [r for r in csv.DictReader(f)]


PAL_NAMES = ["Old Moss", "Wren", "Granny Burl", "Pip", "Hollow Hal", "Juniper", "Knot", "Mabel", "Sleepy Sid", "Fern",
             "Barnaby", "Olive", "Grumble", "Hazel", "Rowan", "Tilly", "Big Ears", "Willa", "Professor Oak", "Clover",
             "Nutmeg", "Bramble", "Auntie Ash", "Sprout", "Thistle", "Rufus", "Elder Elm", "Poppy", "Grinwood", "Maple",
             "Mr. Lichen", "Birdie", "Cedric", "Dot", "Old Owl", "Ivy", "Gnarl", "Basil", "Pebble", "Larch",
             "Mumble", "Daisy", "Sir Bark", "Tumble", "Wisp", "Hum", "Twig", "Nana Fig", "Puddle", "Lantern"]


def load_trees():
    rows = load_csv(os.path.join(AN, "analysis.csv"))
    for r in rows:
        tid = r["id"]
        r["halftone"] = f"/media/analysis/halftone/{tid}.png"
        r["edges"] = f"/media/analysis/edges/{tid}.png"
        r["photo"] = "/media/" + r["file"]
        # choir = a human picked it for its face, OR the normal face detector fires, OR CLIP is sure.
        # (the "guided" detector is NOT used here: it hallucinates a face in ~80% of random trees)
        clip = float(r.get("clip_face_score") or 0)
        human = not r["source"].startswith("inaturalist")
        # (for iNaturalist photos the normal detector mostly found real people, so only CLIP decides there)
        mine = r["source"].startswith("mine")
        r["ensemble"] = "choir" if (mine or clip > 0.5) else "orchestra"
        if r["source"].startswith("curated") and clip <= 0.5:
            r["hidden"] = True       # Commons "faces" CLIP does not see as a face in bark (rocks, carvings, unclear) - left out
        if r["source"].startswith("inaturalist") and int(r.get("machine_strict_faces") or 0) > 0 and clip <= 0.5:
            r["hidden"] = True       # a human face in a tree photo: leave it out
        if r["ensemble"] == "orchestra":
            r["instrument"] = INSTRUMENT.get(r.get("tree_part", ""), "Organ & harp")
        else:
            r["instrument"] = r.get("voice_part", "ALTO")
        part = r.get("tree_part", "")
        r["sound_group"] = (r.get("sound_group") or "") if r["ensemble"] == "choir" else PART_TO_SOUND.get(part, "whole_tree")
        if r["ensemble"] == "choir" and not r["sound_group"]:
            r["sound_group"] = "whole_tree"
        r["label"] = (r.get("common_name") or r.get("species") or "").strip().capitalize()
        if not r["label"] and r["source"].startswith("curated"):
            t = os.path.splitext(os.path.basename(r["file"]))[0]
            r["label"] = ""          # filled from the Commons title below
        r["lines"] = f"/lines/{tid}.png"
    # Commons photos: use their own title as a name
    meta = {os.path.normpath(os.path.join(ROOT, m["file"])): m for m in load_csv(os.path.join(ROOT, "data", "faces_curated_meta.csv"))}
    for r in rows:
        if not r["label"]:
            m = meta.get(os.path.normpath(os.path.join(ROOT, r["file"])), {})
            title = re.sub(r"\.(jpe?g|png|webp)$", "", m.get("title", ""), flags=re.I)
            title = re.sub(r"[_\-]+", " ", re.sub(r"\b(IMG|DSC|P)\s?\d+\b|\d{4,}", "", title)).strip()
            r["label"] = title[:40] if len(title) > 3 else ""
    # Voices: line the choir up from "child / young woman" to "old man" by CLIP's reading,
    # then split it into four equal sections - soprano, alto, tenor, bass - like a real choir.
    order = {"child": 0, "young woman": 1, "old woman": 2, "young man": 3, "old man": 4}
    choir = [r for r in rows if r["ensemble"] == "choir" and not r.get("hidden")]
    choir.sort(key=lambda r: (order.get(r.get("apparent_persona", ""), 2), -float(r.get("persona_confidence") or 0)))
    for i, r in enumerate(choir):
        r["voice_part"] = r["instrument"] = ["SOPRANO", "ALTO", "TENOR", "BASS"][min(3, i * 4 // max(1, len(choir)))]
    n = 0
    for r in rows:
        if r["source"].startswith("mine"):
            n += 1
            r["pal_no"] = n
            r["label"] = PAL_NAMES[(n - 1) % len(PAL_NAMES)]
        r["label"] = r["label"] or "A tree"
    return rows


TREES = load_trees()
BY_ID = {t["id"]: t for t in TREES}
SOUNDS = {}
for s in load_csv(os.path.join(ROOT, "data", "sounds_meta.csv"), SOUND_FIELDS):
    if s.get("file") and os.path.exists(os.path.join(ROOT, s["file"])):
        SOUNDS.setdefault(s["group"], []).append({"url": "/media/" + s["file"], "title": s.get("title", ""),
                                                  "author": s.get("author", ""), "license": s.get("license", "")})
print(f"{len(TREES)} trees, {sum(len(v) for v in SOUNDS.values())} sounds")


# ------------------------------------------------------------------ CLIP (loaded in background)
def _vec(out, proj=None, dim=512):
    """transformers 4 returns a tensor from get_*_features; transformers 5 returns an output object."""
    if not hasattr(out, "norm"):
        v = None
        for k in ("image_embeds", "text_embeds", "pooler_output"):
            v = getattr(out, k, None)
            if v is not None:
                break
        out = v if v is not None else out[0]
    if out.shape[-1] != dim and proj is not None:      # not projected yet
        out = proj(out)
    return out


class Clip:
    def __init__(self):
        self.ready = False
        self.status = "loading"
        self.emb = None
        self.ids = []
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            import numpy as np
            import torch
            from PIL import Image
            from transformers import CLIPModel, CLIPProcessor
            self.np, self.torch, self.Image = np, torch, Image
            name = "openai/clip-vit-base-patch32"
            self.model = CLIPModel.from_pretrained(name).eval()
            self.proc = CLIPProcessor.from_pretrained(name)
            cache = os.path.join(AN, "clip_embeddings.npz")
            ids = [t["id"] for t in TREES]
            done = {}
            if os.path.exists(cache):                     # resume: keep every image already indexed
                z = np.load(cache, allow_pickle=True)
                done = {i: e for i, e in zip(list(z["ids"]), z["emb"])}
            todo = [t for t in TREES if t["id"] not in done]
            if todo:
                print(f"CLIP: indexing {len(todo)} images (only once; progress is saved)...")
            for i in range(0, len(todo), 32):
                imgs = []
                for t in todo[i:i + 32]:
                    try:
                        im = Image.open(os.path.join(ROOT, t["file"])).convert("RGB")
                        im.thumbnail((448, 448))
                        imgs.append(im)
                    except Exception:
                        imgs.append(Image.new("RGB", (224, 224)))
                with torch.no_grad():
                    v = self.img_feats(imgs)
                for t, e in zip(todo[i:i + 32], torch.nn.functional.normalize(v, dim=-1).numpy()):
                    done[t["id"]] = e
                self.status = f"indexing {len(done)}/{len(TREES)}"
                if (i // 32) % 5 == 4 or i + 32 >= len(todo):
                    np.savez(cache, emb=np.array(list(done.values())), ids=np.array(list(done.keys()), dtype=object))
            self.ids = [t["id"] for t in TREES]
            self.emb = np.array([done[i] for i in self.ids]) if done else np.zeros((0, 512))
            self.flag_people()
            self.guess_species()
            self.ready = True
            self.status = "ready"
            print("CLIP: ready")
            threading.Thread(target=pregen_pals, daemon=True).start()
        except Exception as e:  # noqa
            self.status = f"unavailable ({e})"
            print("CLIP unavailable, search uses keywords:", e)

    def flag_people(self):
        """Hide photos that are not really trees: people, buildings, monuments, statues...
        (Commons titles are misleading: "Wood" can be a surname or a place, e.g. "Ronnie Wood", "Newton Wood war memorial".)
        CLIP compares each photo with these descriptions; a photo stays only if a tree description wins."""
        try:
            tree_p = ["a photo of a tree", "a close-up photo of tree bark", "a photo of a tree trunk with a face",
                      "a photo of leaves", "a photo of a forest", "a photo of tree branches", "a photo of a tree stump"]
            other_p = ["a photo of a person", "a portrait of a man", "a portrait of a woman", "a photo of people",
                       "a photo of a building", "a photo of a war memorial", "a photo of a statue", "a photo of a monument",
                       "a photo of a church", "a photo of a street", "a photo of a car", "a photo of a rock formation",
                       "a photo of an animal", "a photo of a wooden carving", "a photo of furniture", "a painting", "a map"]
            prompts = tree_p + other_p
            with self.torch.no_grad():
                v = self.txt_feats(prompts)
            v = self.torch.nn.functional.normalize(v, dim=-1).numpy()
            logits = 100 * self.emb @ v.T
            p = self.np.exp(logits - logits.max(1, keepdims=True))
            p = p / p.sum(1, keepdims=True)
            treeness = p[:, :len(tree_p)].sum(1)
            n = 0
            for i, tid in enumerate(self.ids):
                t = BY_ID[tid]
                if t["source"].startswith("mine"):
                    continue
                need = 0.6 if t["source"].startswith("curated") else 0.4     # Commons photos must be clearly trees
                if treeness[i] < need:
                    t["hidden"] = True
                    n += 1
            print(f"CLIP: hid {n} photos that are not trees (people, buildings, monuments...)")
        except Exception as e:  # noqa
            print("tree filter failed:", e)

    def guess_species(self):
        """For trees without a known species (the ones found by hand / on Commons), let CLIP guess one."""
        try:
            prompts = [f"a photo of the trunk of {a} {sp} tree" for sp in SPECIES for a in ["an" if sp[0] in "aeiou" else "a"]]
            with self.torch.no_grad():
                v = self.txt_feats(prompts)
            v = self.torch.nn.functional.normalize(v, dim=-1).numpy()
            idx = {i: k for k, i in enumerate(self.ids)}
            for t in TREES:
                if t.get("species") or t["id"] not in idx:
                    continue
                sp = SPECIES[int((self.emb[idx[t["id"]]] @ v.T).argmax())]
                t["species_guess"] = sp
                if t["label"].startswith("Tree pal no.") or t["label"] == "A tree":
                    t["label"] = f"{sp.capitalize()} (probably)" if not t["source"].startswith("mine") else t["label"]
        except Exception as e:  # noqa
            print("species guess failed:", e)

    def img_feats(self, imgs):
        # vision tower + projection, called directly: works the same in transformers 4 and 5
        px = self.proc(images=imgs, return_tensors="pt")["pixel_values"]
        return self.model.visual_projection(self.model.vision_model(pixel_values=px).pooler_output)

    def txt_feats(self, texts):
        t = self.proc(text=texts, return_tensors="pt", padding=True)
        return self.model.text_projection(self.model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output)

    def text(self, q):
        with self.torch.no_grad():
            v = self.txt_feats([q])
        return self.torch.nn.functional.normalize(v, dim=-1).numpy()[0]

    def probs(self, img, prompts):
        with self.torch.no_grad():
            inp = self.proc(text=prompts, images=img, return_tensors="pt", padding=True)
            return self.model(**inp).logits_per_image.softmax(dim=1)[0].tolist()


SPECIES = ["oak", "beech", "plane", "birch", "willow", "olive", "baobab", "yew", "pine", "eucalyptus", "banyan",
           "fig", "cedar", "chestnut", "lime", "maple", "ash", "elm", "poplar", "sycamore", "silk floss", "palm",
           "cypress", "juniper", "ginkgo", "camphor", "magnolia", "cherry", "apple", "hornbeam", "alder", "redwood"]
CLIP = Clip()


# ------------------------------------------------------------------ routes
@app.get("/")
def index():
    r = send_from_directory(os.path.join(ROOT, "web"), "index.html")
    r.headers["Cache-Control"] = "no-store"      # always show the newest page
    return r


@app.get("/web/<path:p>")
def web(p):
    return send_from_directory(os.path.join(ROOT, "web"), p)


@app.get("/media/<path:p>")
def media(p):
    full = os.path.normpath(os.path.join(ROOT, p))
    if not full.startswith(ROOT) or not os.path.isfile(full):
        abort(404)
    return send_file(full)


MARK_FILE = os.path.join(AN, "human_marks.json")
MARKS = json.load(open(MARK_FILE, encoding="utf-8")) if os.path.exists(MARK_FILE) else {}


@app.get("/api/trees")
def trees():
    import time
    for _ in range(20):                 # give CLIP a moment (when the index is cached it is ready in seconds)
        if CLIP.ready or not CLIP.status == "loading":
            break
        time.sleep(1)
    return jsonify({"trees": [t for t in TREES if not t.get("hidden")], "clip": CLIP.status, "votes": VOTES, "marks": MARKS})


@app.post("/api/mark")
def mark():
    """A visitor draws where they see the face (box in 0-1 coordinates of the photo)."""
    d = request.get_json(force=True)
    tid, box = d.get("id"), d.get("box")
    if tid not in BY_ID or not isinstance(box, list) or len(box) != 4:
        abort(400)
    box = [round(min(1, max(0, float(v))), 4) for v in box]
    with VOTE_LOCK:
        MARKS.setdefault(tid, []).append(box)
        with open(MARK_FILE, "w", encoding="utf-8") as f:
            json.dump(MARKS, f)
    return jsonify({"marks": MARKS[tid]})


@app.get("/lines/<tid>.png")
def lines(tid):
    """Line drawing of the photo (edge detection), made on demand and cached. No machine boxes."""
    t = BY_ID.get(tid)
    if not t:
        abort(404)
    out_dir = os.path.join(AN, "lines")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, tid + ".png")
    if not os.path.exists(out):
        import cv2
        import numpy as np
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, t["file"]), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            abort(404)
        sc = 700 / max(img.shape)
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        e = cv2.Canny(cv2.GaussianBlur(img, (0, 0), 3.5), 25, 60)
        canvas = np.full((*img.shape, 3), (220, 232, 237), np.uint8)   # paper (BGR)
        canvas[e > 0] = (23, 26, 27)                                    # ink
        cv2.imencode(".png", canvas)[1].tofile(out)
    return send_file(out)


# ------------------------------------------------------------------ "Do you see a face?" votes
VOTE_FILE = os.path.join(AN, "votes.json")
VOTE_LOCK = threading.Lock()
VOTES = json.load(open(VOTE_FILE, encoding="utf-8")) if os.path.exists(VOTE_FILE) else {}
random.seed(7)
_controls = [t["id"] for t in TREES if t["source"].startswith("inaturalist") and not t.get("hidden")]
# the voting pool: every tree a human found a face in + the same number of random trees as a control
VOTE_POOL = [t["id"] for t in TREES if t["source"].startswith("mine")] or [t["id"] for t in TREES if not t["source"].startswith("inaturalist")]
VOTE_POOL += random.sample(_controls, min(len(_controls), max(len(VOTE_POOL), 20)))
random.seed()


@app.get("/api/vote/next")
def vote_next():
    seen = set((request.args.get("seen") or "").split(","))
    pool = [i for i in VOTE_POOL if i not in seen] or VOTE_POOL
    if not pool:
        return jsonify({"tree": None})
    least = min(sum(VOTES.get(i, {}).values()) for i in pool)     # prefer trees with fewest votes
    cand = [i for i in pool if sum(VOTES.get(i, {}).values()) <= least + 1]
    return jsonify({"tree": BY_ID[random.choice(cand)], "pool": len(VOTE_POOL)})


@app.post("/api/vote")
def vote():
    d = request.get_json(force=True)
    tid, ans = d.get("id"), d.get("answer")
    if tid not in BY_ID or ans not in ("yes", "no"):
        abort(400)
    with VOTE_LOCK:
        v = VOTES.setdefault(tid, {"yes": 0, "no": 0})
        v[ans] += 1
        with open(VOTE_FILE, "w", encoding="utf-8") as f:
            json.dump(VOTES, f)
        with open(os.path.join(AN, "votes_log.csv"), "a", encoding="utf-8") as f:   # one line per vote, no personal data
            import datetime
            f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')},{tid},{ans}\n")
    t = BY_ID[tid]
    return jsonify({"votes": v, "machine": {"strict": int(t.get("machine_strict_faces") or 0) > 0,
                                            "guided": int(t.get("machine_guided_faces") or 0) > 0,
                                            "clip": t.get("clip_face_score", "")},
                    "total_votes": sum(sum(x.values()) for x in VOTES.values())})


@app.get("/api/sounds")
def sounds():
    return jsonify(SOUNDS)


@app.get("/api/search")
def search():
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify({"mode": "none", "ids": []})
    if CLIP.ready and len(CLIP.ids):
        v = CLIP.text(f"a photo of a tree that feels {q}")
        sims = CLIP.emb @ v
        order = sims.argsort()[::-1][:48]
        return jsonify({"mode": "clip", "ids": [CLIP.ids[i] for i in order]})
    words = q.lower().split()
    hits = [t["id"] for t in TREES if any(w in " ".join(str(v) for v in t.values()).lower() for w in words)]
    return jsonify({"mode": "keyword", "ids": hits[:48]})


def tree_face_spot(t):
    """Where the face sits in a tree photo: visitors' marks first, else the detector's box. (cx, cy, size) in 0-1."""
    marks = MARKS.get(t["id"])
    if marks:
        x, y, w, h = [sum(m[i] for m in marks) / len(marks) for i in range(4)]
        return x + w / 2, y + h / 2, max(w, h)
    if t.get("face_box"):
        if "_dims" not in t:
            from PIL import Image
            try:
                W, H = Image.open(os.path.join(ROOT, t["file"])).size
                sc = min(1.0, 900 / max(W, H))
                t["_dims"] = (W * sc, H * sc)
            except Exception:
                t["_dims"] = None
        if t["_dims"]:
            x, y, w, h = map(float, t["face_box"].split())
            W, H = t["_dims"]
            return (x + w / 2) / W, (y + h / 2) / H, max(w / W, h / H)
    return 0.5, 0.4, 0.3


FRAME = 5 / 6   # face marks are stored as fractions of the 5:6 card frame (photo shown with object-fit: cover)


def tree_face_crop(t):
    """The face region of a tree photo, in grey, with a small margin. Visitors' marks first, else the Haar box."""
    from PIL import Image, ImageOps
    im = ImageOps.grayscale(Image.open(os.path.join(ROOT, t["file"])))
    W, H = im.size
    box = None
    marks = MARKS.get(t["id"])
    if marks:
        x, y, w, h = marks[0]
        a = W / H
        fx, fy = (FRAME / a, 1.0) if a > FRAME else (1.0, a / FRAME)
        ox, oy = (1 - fx) / 2, (1 - fy) / 2
        box = [(ox + x * fx) * W, (oy + y * fy) * H, w * fx * W, h * fy * H]
    elif t.get("face_box"):
        sc = min(1.0, 900 / max(W, H))
        box = [v / sc for v in map(float, t["face_box"].split())]
    if not box:
        return im
    x, y, w, h = box
    m = 0.15 * max(w, h)
    return im.crop((max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)))


PAL_EMB = {}


def pal_embeddings(pals):
    """CLIP embeddings of the pals' face regions, made once and kept in memory."""
    todo = [t for t in pals if t["id"] not in PAL_EMB]
    if todo:
        with CLIP.torch.no_grad():
            v = CLIP.img_feats([tree_face_crop(t).convert("RGB") for t in todo])
        for t, e in zip(todo, CLIP.torch.nn.functional.normalize(v, dim=-1).numpy()):
            PAL_EMB[t["id"]] = e
    return CLIP.np.array([PAL_EMB[t["id"]] for t in pals])


@app.post("/api/pair")
def pair():
    """Meet your tree pal. A Haar face detector finds the visitor's face in one camera frame; CLIP compares
    that face (in grey, so skin and bark colour do not decide) with the face regions of the 50 manually
    collected trees, and the most similar tree is the pal. The frame is analysed in memory and thrown away."""
    import cv2
    import numpy as np
    from PIL import Image
    data = request.get_json(force=True)
    raw = base64.b64decode(re.sub(r"^data:image/\w+;base64,", "", data.get("image", "")))
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    del raw
    if img is None:
        abort(400)
    det = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    faces = det.detectMultiScale(cv2.equalizeHist(img), 1.1, 5, minSize=(40, 40))
    if not len(faces):
        del img
        return jsonify({"found": False})
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    m = int(0.15 * max(w, h))
    face = img[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
    del img
    pals = [t for t in TREES if t["source"].startswith("mine")] or [t for t in TREES if t["ensemble"] == "choir"]
    if CLIP.ready:
        with CLIP.torch.no_grad():
            v = CLIP.img_feats([Image.fromarray(face).convert("RGB")])
        del face
        you = CLIP.torch.nn.functional.normalize(v, dim=-1).numpy()[0]
        sims = pal_embeddings(pals) @ you
        i = int(sims.argmax())
        return jsonify({"found": True, "method": "clip", "similarity": round(float(sims[i]), 3), "tree": pals[i]})
    del face
    return jsonify({"found": True, "method": "random", "tree": random.choice(pals)})   # CLIP still loading


def pick_model():
    """Use llama3.2 if it is installed, otherwise whatever model Ollama already has."""
    import urllib.request
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as r:
            names = [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return OLLAMA_MODEL
    for n in names:
        if n.split(":")[0] == OLLAMA_MODEL:
            return n
    return names[0] if names else OLLAMA_MODEL


def ollama(prompt):
    import urllib.request
    global OLLAMA_MODEL
    OLLAMA_MODEL = pick_model()
    body = json.dumps({"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read())["response"].strip()


STORY_FILE = os.path.join(AN, "stories.json")
STORIES = json.load(open(STORY_FILE, encoding="utf-8")) if os.path.exists(STORY_FILE) else {}
STORY_LOCK = threading.Lock()


def wiki(title):
    import urllib.parse
    import urllib.request
    try:
        url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_"))
        req = urllib.request.Request(url, headers={"User-Agent": "TreeChoir student project (UCL Bartlett DfPI)"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read()).get("extract", "")[:900]
    except Exception:
        return ""


def get_story(t):
    if t["id"] in STORIES:
        return STORIES[t["id"]]
    kind = t.get("common_name") or t.get("species") or t.get("species_guess") or "tree"
    where = t.get("place_guess") or (t.get("country_query") if t.get("country_query") not in ("", "worldwide") else "") or "a park"
    facts = wiki(t.get("species") or kind) or wiki(kind + " tree")
    lore = wiki("Sacred trees")
    prompt = (f"Write as the spirit of a {kind} tree that lives in {where}. People see a face in its bark.\n"
              f"Facts about this kind of tree (Wikipedia): {facts}\nFolklore about sacred trees (Wikipedia): {lore[:500]}\n" +
              (f"Your name is {t['label']}.\n" if t["source"].startswith("mine") else "") +
              "Reply in plain, simple English, exactly in this format:\n"
              "NAME: <" + (t["label"] if t["source"].startswith("mine") else "a short first name for this tree") + ">\n"
              "STORY: <three short sentences: who you are, something true about your kind of tree, one memory from your place>")
    try:
        text = ollama(prompt)
        name = re.search(r"NAME:\s*(.+)", text)
        story = re.search(r"STORY:\s*(.+)", text, re.S)
        out = {"name": (t["label"] if t["source"].startswith("mine") else (name.group(1).strip(" *\"") if name else ""))[:30],
               "story": (story.group(1).strip() if story else text).strip(), "agent": OLLAMA_MODEL,
               "source": "Wikipedia: " + (t.get("species") or kind)}
    except Exception as e:  # noqa
        return {"name": "", "story": "The local agent is not running. Open Ollama and try again.", "agent": "offline"}
    with STORY_LOCK:
        STORIES[t["id"]] = out
        with open(STORY_FILE, "w", encoding="utf-8") as f:
            json.dump(STORIES, f, ensure_ascii=False, indent=1)
    return out


def pregen_pals():
    """Write the 50 tree pals' names and stories in the background, so the pal page is instant."""
    for t in TREES:
        if t["source"].startswith("mine") and t["id"] not in STORIES:
            s = get_story(t)
            if s.get("agent") == "offline":
                return
    print("Tree pal stories ready")


@app.post("/api/story")
def story():
    t = BY_ID.get(request.get_json(force=True).get("id", ""))
    if not t:
        abort(404)
    return jsonify(get_story(t))


@app.get("/api/stories")
def stories():
    return jsonify(STORIES)


def dots_png(t):
    """Halftone dots of a tree photo: black ink on a transparent sheet (for Blender). Cached."""
    out_dir = os.path.join(AN, "dots")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, t["id"] + ".png")
    if os.path.exists(out):
        return out
    import cv2
    import numpy as np
    img = cv2.imdecode(np.fromfile(os.path.join(ROOT, t["file"]), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    sc = 360 / max(img.shape)
    img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    img = cv2.equalizeHist(img)
    h, w = img.shape
    cell = 7
    canvas = np.zeros((h, w, 4), np.uint8)
    for y in range(0, h - cell + 1, cell):
        for x in range(0, w - cell + 1, cell):
            d = 1 - img[y:y + cell, x:x + cell].mean() / 255.0
            r = cell * 0.5 * d ** 0.5
            if r > 0.6:
                cv2.circle(canvas, (x + cell // 2, y + cell // 2), int(round(r)), (0, 0, 0, 255), -1, cv2.LINE_AA)
    cv2.imencode(".png", canvas)[1].tofile(out)
    return out


CHORDS = [  # A - F#m - D - E, one chord every 10 s (Hz for BASS, TENOR, ALTO, SOPRANO)
    {"BASS": 110.0, "TENOR": 164.81, "ALTO": 277.18, "SOPRANO": 440.0},
    {"BASS": 92.5, "TENOR": 185.0, "ALTO": 277.18, "SOPRANO": 440.0},
    {"BASS": 146.83, "TENOR": 185.0, "ALTO": 293.66, "SOPRANO": 440.0},
    {"BASS": 82.41, "TENOR": 164.81, "ALTO": 246.94, "SOPRANO": 415.3},
]
VOWEL_FORMANTS = {"SOPRANO": (800, 1150), "ALTO": (750, 1100), "TENOR": (450, 800), "BASS": (400, 750)}  # a, a, o, o


def choir_wav(voice, seconds=40, sr=22050):
    """One voice of the tree choir as a WAV file: a slow A-F#m-D-E progression sung on a vowel. Cached."""
    out_dir = os.path.join(AN, "blender_audio")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"choir_{voice}.wav")
    if os.path.exists(out):
        return out
    import wave
    import numpy as np
    n = seconds * sr
    t = np.arange(n) / sr
    seg = seconds / len(CHORDS)
    target = np.array([CHORDS[min(len(CHORDS) - 1, int(x // seg))][voice] for x in t[::sr // 100]])
    target = np.repeat(target, sr // 100)[:n]
    k = sr // 4                                            # 0.25 s glide between notes
    f0 = np.convolve(np.pad(target, (k, k), mode="edge"), np.ones(k) / k, mode="same")[k:k + n]
    f0 = f0 * (1 + 0.006 * np.sin(2 * np.pi * 5.2 * t))   # vibrato
    phase = 2 * np.pi * np.cumsum(f0) / sr
    F1, F2 = VOWEL_FORMANTS[voice]
    y = np.zeros(n)
    for h in range(1, int(7000 / f0.min())):
        fh = h * f0
        amp = (np.exp(-((fh - F1) / 110) ** 2) + 0.7 * np.exp(-((fh - F2) / 140) ** 2) + 0.04) / h ** 0.6
        amp[fh > 7000] = 0
        y += amp * np.sin(h * phase)
    breath = np.random.default_rng(1).normal(0, 1, n)
    y += 0.015 * np.convolve(breath, np.ones(6) / 6, mode="same") * np.abs(y).mean() * 20
    swell = 0.75 + 0.25 * np.sin(2 * np.pi * t / seg - np.pi / 2) ** 2
    fade = np.minimum(1, np.minimum(t / 0.05, (seconds - t) / 0.05))   # tiny fades so the loop does not click
    y = y * swell * fade
    y = (y / np.abs(y).max() * 0.8 * 32767).astype(np.int16)
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(y.tobytes())
    return out


PART_GROUP = {"whole tree": "whole_tree"}


def blender_sounds(selection):
    """WAV per choir voice + one recorded sound per orchestra tree part (absolute paths)."""
    voices = sorted({t.get("voice_part") or "ALTO" for t in selection if t["ensemble"] == "choir"})
    choir = {v: choir_wav(v) for v in voices}
    rings = {}
    for t in selection:
        if t["ensemble"] != "orchestra":
            continue
        part = t.get("tree_part") or "whole_tree"
        if part in rings:
            continue
        group = SOUNDS.get(PART_GROUP.get(part, part)) or []
        if group:
            s = random.choice(group)
            p = os.path.join(ROOT, s["url"][len("/media/"):])
            if os.path.exists(p):
                rings[part] = p
    return choir, rings


def blender_script(selection, choir_wavs=None, ring_sounds=None):
    """Abstract halftone scene: the choir as four printing inks (CMYK), the orchestra as rings of dots.

    Each voice is printed like one colour plate of a newspaper photo:
      SOPRANO = yellow (screen angle 0), ALTO = magenta (75), TENOR = cyan (15), BASS = black (45).
    Every singing tree is a floating sheet of its own halftone dots in its voice's ink, on a tilted
    ring whose tilt comes from that ink's screen angle. The orchestra lies on the floor as ripples of
    dots, one ring per tree part, dot size rising and falling like a sound wave.
    """
    choir = [t for t in selection if t["ensemble"] == "choir"]
    orch = [t for t in selection if t["ensemble"] == "orchestra"]
    voices = {}
    for t in choir:
        voices.setdefault(t.get("voice_part") or "ALTO", []).append(t)
    plates = []
    for v, mem in voices.items():
        for t in mem[:30]:
            p = dots_png(t)
            if p:
                plates.append((v, p, t["id"]))
    sections = {}
    for t in orch:
        sections.setdefault(t.get("tree_part") or "whole_tree", 0)
        sections[t.get("tree_part") or "whole_tree"] += 1
    rings = sorted(sections.items(), key=lambda kv: -kv[1])[:9]
    choir_wavs = choir_wavs or {}
    ring_sounds = ring_sounds or {}
    return f'''
import bpy, bmesh, math, random
from mathutils import Vector, Matrix
random.seed(11)
plates = {json.dumps(plates)}
rings = {json.dumps(rings)}
choir_wavs = {json.dumps(choir_wavs)}
ring_sounds = {json.dumps(ring_sounds)}
scene = bpy.context.scene
col = bpy.data.collections.get("TreeChoir") or bpy.data.collections.new("TreeChoir")
if col.name not in scene.collection.children: scene.collection.children.link(col)
for o in list(col.objects): bpy.data.objects.remove(o, do_unlink=True)

def put(o):
    for c in o.users_collection: c.objects.unlink(o)
    col.objects.link(o)

PAPER = (0.93, 0.91, 0.86)
INK = {{"SOPRANO": (1.0, 0.82, 0.0), "ALTO": (0.86, 0.0, 0.45), "TENOR": (0.0, 0.62, 0.88), "BASS": (0.06, 0.06, 0.07)}}
ANGLE = {{"SOPRANO": 0, "ALTO": 75, "TENOR": 15, "BASS": 45}}
RADIUS = {{"SOPRANO": 2.6, "ALTO": 3.4, "TENOR": 4.2, "BASS": 5.0}}
HEIGHT = {{"SOPRANO": 4.6, "ALTO": 3.7, "TENOR": 2.9, "BASS": 2.1}}

# paper world, flat ink look
w = scene.world or bpy.data.worlds.new("World"); scene.world = w; w.use_nodes = True
bg = w.node_tree.nodes.get("Background")
if bg: bg.inputs[0].default_value = (*PAPER, 1); bg.inputs[1].default_value = 1.0
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try: scene.render.engine = eng; break
    except Exception: pass
try: scene.view_settings.view_transform = "Standard"
except Exception: pass

def ink_mat(name, rgb, img=None, alpha=1.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (*rgb, 1)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    if img:
        tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img; tex.interpolation = "Closest"
        mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = alpha
        nt.links.new(tex.outputs["Alpha"], mul.inputs[0]); nt.links.new(mul.outputs[0], mix.inputs[0])
    else:
        mix.inputs[0].default_value = alpha
    nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
        try: setattr(m, attr, val)
        except Exception: pass
    try: m.use_backface_culling = False
    except Exception: pass
    return m

# --- the choir: four tilted rings of halftone sheets, one ink per voice
count = {{}}
for v, path, tid in plates:
    count[v] = count.get(v, 0) + 1
idx = {{}}
n_plates = 0
for v, path, tid in plates:
    k = idx.get(v, 0); idx[v] = k + 1
    a = 2 * math.pi * k / max(1, count[v]) + math.radians(ANGLE[v])
    tilt = Matrix.Rotation(math.radians(ANGLE[v]) * 0.22, 4, "X") @ Matrix.Rotation(math.radians(ANGLE[v]), 4, "Z")
    local = Vector((math.cos(a) * RADIUS[v], math.sin(a) * RADIUS[v], 0))
    pos = tilt @ local + Vector((0, 0, HEIGHT[v] + random.uniform(-0.25, 0.25)))
    try: img = bpy.data.images.load(path, check_existing=True)
    except Exception: continue
    iw, ih = img.size; s = 1.25 / max(iw, ih, 1)
    bpy.ops.mesh.primitive_plane_add(size=1, location=pos)
    p = bpy.context.active_object; p.name = "voice_" + v.lower() + "_" + tid
    p.scale = (iw * s, ih * s, 1)
    out_dir = Vector((pos.x, pos.y, 0)).normalized()
    p.rotation_mode = "QUATERNION"; p.rotation_quaternion = out_dir.to_track_quat("Z", "Y")
    p.rotation_mode = "XYZ"; p.rotation_euler.rotate_axis("Z", random.uniform(-0.15, 0.15))
    p.data.materials.append(ink_mat("ink_" + tid, INK[v], img, 0.92))
    put(p); n_plates += 1

# --- the orchestra: rings of dots on the floor, one ring per tree part, dots swell like a sound wave
dot_mat = ink_mat("ink_orchestra", INK["BASS"])
n_dots = 0
for ri, (part, members) in enumerate(rings):
    bm = bmesh.new()
    R = 1.2 + ri * 0.75
    nd = int(40 + R * 34)
    waves = 3 + ri
    amp = min(1.0, 0.35 + members / 120)
    for j in range(nd):
        a = 2 * math.pi * j / nd
        size = 0.03 + 0.11 * amp * (0.5 + 0.5 * math.sin(a * waves + ri))
        if size < 0.035: continue
        m = Matrix.Translation((math.cos(a) * R, math.sin(a) * R, 0.01 + ri * 0.002))
        bmesh.ops.create_circle(bm, cap_ends=True, segments=12, radius=size, matrix=m)
        n_dots += 1
    me = bpy.data.meshes.new("orchestra_" + part); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new("orchestra_" + part, me); col.objects.link(o)
    o.data.materials.append(dot_mat)

# --- a soft column of drifting dots: the sound rising from the orchestra to the choir
bm = bmesh.new()
for j in range(420):
    z = random.uniform(0.2, 6.2); r = random.uniform(0, 0.6 + z * 0.35); a = random.uniform(0, 2 * math.pi)
    size = 0.015 + 0.05 * (1 - z / 6.5) * random.random()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=size, matrix=Matrix.Translation((math.cos(a) * r, math.sin(a) * r, z)))
me = bpy.data.meshes.new("rising_sound"); bm.to_mesh(me); bm.free()
o = bpy.data.objects.new("rising_sound", me); col.objects.link(o)
o.data.materials.append(ink_mat("ink_rising", INK["BASS"], None, 0.55))


# --- sound: speakers in 3D. The camera is the listener, so whatever it passes gets louder.
FPS = 24; LOOP = 40 * FPS
scene.render.fps = FPS; scene.frame_start = 1; scene.frame_end = LOOP
try: scene.sync_mode = "AUDIO_SYNC"
except Exception: pass
try: scene.audio_distance_model = "INVERSE_CLAMPED"
except Exception: pass
import aud
def sound_len(path):
    try:
        s = aud.Sound(path); return max(1.0, s.length / s.specs[0])
    except Exception: return 12.0
def speaker(name, path, loc, vol):
    snd = bpy.data.sounds.load(path, check_existing=True)
    L = int(sound_len(path) * FPS)
    start, first, made = 1, None, 0
    while start <= LOOP and made < 40:
        bpy.ops.object.speaker_add(location=loc)
        sp = bpy.context.active_object; sp.name = name + ("" if made == 0 else "_loop%d" % made)
        sp.data.sound = snd; sp.data.volume = vol
        sp.data.distance_reference = 2.0; sp.data.attenuation = 1.2
        sp.empty_display_size = 0.25
        st = sp.animation_data.nla_tracks[0].strips[0]
        st.frame_end = start + L; st.frame_start = start
        put(sp); start += L; made += 1
    return made
n_speakers = 0
for v, path in choir_wavs.items():
    if v not in RADIUS: continue
    for q in range(3):
        a = 2 * math.pi * q / 3 + math.radians(ANGLE[v])
        loc = (math.cos(a) * RADIUS[v], math.sin(a) * RADIUS[v], HEIGHT[v])
        n_speakers += speaker("sing_" + v.lower() + str(q), path, loc, 0.55)
for ri, (part, members) in enumerate(rings):
    path = ring_sounds.get(part)
    if not path: continue
    R = 1.2 + ri * 0.75
    for q in range(2):
        a = math.pi * q + ri * 0.9
        n_speakers += speaker("play_" + part.replace(" ", "_") + str(q), path, (math.cos(a) * R, math.sin(a) * R, 0.3), 0.7)

# --- camera slowly circles the ensemble once per loop (press Space to play)
orbit = bpy.data.objects.new("camera_orbit", None); col.objects.link(orbit)
drv = orbit.driver_add("rotation_euler", 2).driver; drv.type = "SCRIPTED"; drv.expression = "frame*2*pi/%d" % LOOP

# --- camera: low, looking up into the choir, shallow focus
target = bpy.data.objects.new("look_here", None); target.location = (0, 0, 3.0); col.objects.link(target)
cam_data = bpy.data.cameras.new("TreeChoirCam"); cam_data.lens = 28
cam_data.dof.use_dof = True; cam_data.dof.focus_object = target; cam_data.dof.aperture_fstop = 2.2
cam = bpy.data.objects.new("TreeChoirCam", cam_data); cam.location = (0.8, -10.5, 1.4); col.objects.link(cam)
cam.parent = orbit
c = cam.constraints.new("TRACK_TO"); c.target = target; c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"
scene.camera = cam
scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
scene.frame_set(1)
result = {{"choir_sheets": n_plates, "orchestra_dots": n_dots, "voices": sorted(count), "speakers": n_speakers,
          "how_to_listen": "Numpad 0 for the camera, then press Space"}}
'''

@app.post("/api/blender")
def blender():
    ids = (request.get_json(silent=True) or {}).get("ids") or []
    sel = [BY_ID[i] for i in ids if i in BY_ID] or [t for t in TREES if not t.get("hidden")]
    code = blender_script(sel, *blender_sounds(sel))
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    script_path = os.path.join(ROOT, "out", "blender_ensemble.py")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code)
    # Two Blender MCP add-ons are in use:
    #  - Blender's official "Blender MCP" add-on: null-terminated JSON {"type": "execute", "code": ...}
    #  - the community add-on (addon.py, "BlenderMCP" panel): JSON {"type": "execute_code", "params": {"code": ...}}
    # Try the official format first, then the community format.
    errors = []
    for fmt in ("official", "community"):
        try:
            with socket.create_connection((BLENDER_HOST, BLENDER_PORT), timeout=5) as sock:
                if fmt == "official":
                    sock.sendall((json.dumps({"type": "execute", "code": code, "strict_json": False}) + "\0").encode())
                else:
                    sock.sendall(json.dumps({"type": "execute_code", "params": {"code": code}}).encode())
                sock.settimeout(150)
                buf = b""
                while True:
                    try:
                        chunk = sock.recv(65536)
                    except socket.timeout:
                        break
                    if not chunk:
                        break
                    buf += chunk
                    if b"\0" in buf:
                        break
                    if fmt == "community":
                        try:
                            json.loads(buf.decode())
                            break                      # a complete JSON reply
                        except ValueError:
                            pass
                reply = buf.split(b"\0")[0].decode(errors="ignore")
            if not reply:
                errors.append(f"{fmt}: no reply")
                continue
            if '"status": "error"' in reply or '"status":"error"' in reply:
                errors.append(f"{fmt}: {reply[:300]}")
                if "Unknown" in reply or "type" in reply.lower():
                    continue
                return jsonify({"ok": False, "via": f"Blender MCP ({fmt})", "hint": "Blender answered with an error",
                                "reply": reply[:600], "script": script_path})
            return jsonify({"ok": True, "via": f"Blender MCP ({fmt} add-on)", "reply": reply[:300], "script": script_path})
        except Exception as e:  # noqa
            errors.append(f"{fmt}: {e}")
            if isinstance(e, ConnectionRefusedError) and fmt == "official":
                break
    return jsonify({"ok": False, "via": "script file", "script": script_path, "error": " | ".join(errors),
                    "hint": "Blender MCP not reachable. Start the MCP server in Blender (port 9876), or open the script in Blender's Scripting tab and press Run."})

if __name__ == "__main__":
    share = os.environ.get("TREECHOIR_SHARE") == "1"
    host = "0.0.0.0" if share else "127.0.0.1"
    print("TreeChoir: open http://127.0.0.1:5050")
    if share:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            print(f"Visitors on the same Wi-Fi can open: http://{s.getsockname()[0]}:5050/#vote")
            s.close()
        except OSError:
            pass
    import webbrowser
    if os.environ.get("TREECHOIR_NOBROWSER") != "1":
      threading.Timer(2.0, lambda: webbrowser.open("http://127.0.0.1:5050/" + ("#vote" if share else ""))).start()
    app.run(host=host, port=5050, debug=False, threaded=True)
