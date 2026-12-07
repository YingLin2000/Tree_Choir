"""Abstract Blender scene: every tree is one dot, the threshold is a plane.

Three fields of dots side by side, one per model (CLIP, ordinary face detector,
pareidolia detector). In each field the trees are sorted by that model's face score:
higher score = further back and higher up, so the dots form risers like a choir.
Red dot = a person sees a face in this tree. Black dot = no one marked a face.

A thin plane cuts through each field at the threshold. It moves up and down over
40 seconds. Choir speakers above each field get louder as more dots rise above the
plane; an orchestra speaker in front gets louder as more dots fall below it.
The camera moves from field to field, so you hear one model at a time.

Needs analysis/detector_scores.csv (pareidolia/score_all.py). Blender must be open
with the MCP add-on on port 9876. The script is also saved to
out/blender_threshold_scene.py so it can be pasted into Blender's Text Editor.

    py pareidolia\\blender_threshold.py
"""
import csv
import json
import os
import socket
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "analysis")


def visible_ids():
    """Trees the site shows (hidden people, monuments etc. left out). Falls back to all."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:5050/api/trees", timeout=10) as r:
            return {t["id"] for t in json.load(r)["trees"]}
    except Exception as e:  # noqa
        print("Site not running, using every tree:", e)
        return None


def collect():
    rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(A, "analysis.csv"), encoding="utf-8"))}
    scores = {r["id"]: r for r in csv.DictReader(open(os.environ.get("SCORES_CSV") or os.path.join(A, "detector_scores.csv"), encoding="utf-8"))}
    marks = json.load(open(os.path.join(A, "human_marks.json")))
    votes = json.load(open(os.path.join(A, "votes.json")))
    keep = visible_ids()
    trees = []
    for tid, r in rows.items():
        if keep is not None and tid not in keep or tid not in scores:
            continue
        v = votes.get(tid, {"yes": 0, "no": 0})
        human = r["source"].startswith("mine") or tid in marks or v["yes"] > v["no"]
        s = scores[tid]
        trees.append([1 if human else 0, float(r["clip_face_score"] or 0),
                      float(s["plain_score"] or 0), float(s["pareidolia_score"] or 0)])
    return trees


def sounds():
    choir = {v: os.path.join(A, "blender_audio", f"choir_{v}.wav") for v in ("SOPRANO", "ALTO", "TENOR", "BASS")}
    choir = {k: p for k, p in choir.items() if os.path.exists(p)}
    orch = ""
    bark = os.path.join(ROOT, "data", "sounds", "bark")
    if os.path.isdir(bark):
        files = sorted(f for f in os.listdir(bark) if f.lower().endswith((".mp3", ".wav", ".ogg", ".flac")))
        if files:
            orch = os.path.join(bark, files[0])
    return choir, orch


SCENE = r'''
import bpy, bmesh, math, json
from mathutils import Matrix

D = json.loads(r"""__DATA__""")
TREES = D["trees"]            # [human, clip, plain, pareidolia]
FIELDS = [(1, "CLIP"), (2, "ordinary face detector"), (3, "pareidolia detector")]
scene = bpy.context.scene

# ---- fresh collection
NAME = "TreeChoir_threshold"
old = bpy.data.collections.get(NAME)
if old:
    for o in list(old.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(old)
for c in list(scene.collection.children):       # hide the older ensemble scene if it is there
    if c.name != NAME:
        c.hide_viewport = True; c.hide_render = True
col = bpy.data.collections.new(NAME); scene.collection.children.link(col)

# ---- paper world
world = scene.world or bpy.data.worlds.new("World"); scene.world = world; world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.92, 0.915, 0.9, 1); bg.inputs[1].default_value = 1.0
try:                                    # "Standard" keeps the paper colour as it is (AgX/Filmic turn it grey)
    scene.view_settings.view_transform = "Standard"; scene.view_settings.look = "None"
except Exception: pass

def mat(name, rgba, alpha=1.0, emission=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = rgba
    b.inputs["Roughness"].default_value = 0.85
    if emission:
        for key in ("Emission Color", "Emission"):
            if key in b.inputs:
                b.inputs[key].default_value = rgba; break
        if "Emission Strength" in b.inputs:
            b.inputs["Emission Strength"].default_value = emission
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
        for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
            try: setattr(m, attr, val)
            except Exception: pass
    m.diffuse_color = (rgba[0], rgba[1], rgba[2], alpha)
    return m

RED = mat("tc_red", (0.68, 0.02, 0.013, 1), emission=0.4)
BLACK = mat("tc_black", (0.012, 0.012, 0.012, 1))
SHADOW = mat("tc_shadow", (0.35, 0.35, 0.34, 1))
PLANE = mat("tc_threshold", (0.97, 0.96, 0.94, 1), alpha=0.55)

def put(o):
    for c in o.users_collection: c.objects.unlink(o)
    col.objects.link(o)

def dot_mesh(name, points, radius, material, flat=False):
    bm = bmesh.new()
    for p in points:
        M = Matrix.Translation(p)
        if flat:
            bmesh.ops.create_circle(bm, cap_ends=True, segments=10, radius=radius, matrix=M)
        else:
            bmesh.ops.create_icosphere(bm, subdivisions=1, radius=radius, matrix=M)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for poly in me.polygons: poly.use_smooth = True
    o = bpy.data.objects.new(name, me); col.objects.link(o); o.data.materials.append(material)
    return o

def label(text, loc, size=0.45):
    cu = bpy.data.curves.new(text[:20], "FONT"); cu.body = text; cu.size = size; cu.align_x = "CENTER"
    o = bpy.data.objects.new("label_" + text[:20], cu); o.location = loc; o.rotation_euler = (math.radians(90), 0, 0)
    col.objects.link(o); o.data.materials.append(BLACK)
    return o

# ---- layout: per field, trees sorted by that model's score form rising rows
W, H, COLS, DY, GAP = 11.0, 5.0, 46, 0.24, 40.0   # wide gap: one field per camera view
rows_n = math.ceil(len(TREES) / COLS)
DEPTH = rows_n * DY
centers = {}
for k, (idx, name) in enumerate(FIELDS):
    cx = (k - 1) * (W + GAP); centers[idx] = cx
    order = sorted(range(len(TREES)), key=lambda i: TREES[i][idx])
    red, black, floor = [], [], []
    for rank, i in enumerate(order):
        r, c = divmod(rank, COLS)
        if r % 2: c = COLS - 1 - c                     # snake order keeps neighbours close
        x = cx - W / 2 + c * W / (COLS - 1)
        y = r * DY
        z = 0.15 + TREES[i][idx] * H
        (red if TREES[i][0] else black).append((x, y, z))
        floor.append((x, y, 0.002))
    dot_mesh("dots_red_" + str(idx), red, 0.085, RED)
    dot_mesh("dots_black_" + str(idx), black, 0.06, BLACK)
    dot_mesh("floor_" + str(idx), floor, 0.035, SHADOW, flat=True)

# no text in the scene: the site explains the colours and names the fields

# ---- the threshold: one plane per field, all following one empty that moves up and down
FPS, LOOP = 24, 40 * 24
scene.render.fps = FPS; scene.frame_start = 1; scene.frame_end = LOOP
th = bpy.data.objects.new("threshold", None); col.objects.link(th)
KEYS = [(1, 0.5), (LOOP * 0.25, 0.9), (LOOP * 0.6, 0.12), (LOOP, 0.5)]
for idx, cx in centers.items():                       # planes are children of the empty, at its height
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
    p = bpy.context.active_object; p.name = "threshold_plane_" + str(idx)
    p.data.transform(Matrix.Diagonal((W + 0.8, DEPTH + 0.8, 1, 1)))   # size in the mesh, so the red edge stays thin
    put(p); p.data.materials.append(PLANE)
    p.parent = th; p.location = (cx, DEPTH / 2, 0)
    rim = p.copy(); rim.data = p.data.copy(); rim.name = "threshold_edge_" + str(idx); col.objects.link(rim)
    rim.data.materials.clear(); rim.data.materials.append(RED)
    w = rim.modifiers.new("edge", "WIREFRAME"); w.thickness = 0.03; w.use_relative_offset = False
    rim.parent = th; rim.location = (cx, DEPTH / 2, 0)
for f, t in KEYS:
    th.location.z = 0.15 + t * H; th.keyframe_insert("location", index=2, frame=int(f))

def t_at(f):
    for (f0, t0), (f1, t1) in zip(KEYS, KEYS[1:]):
        if f0 <= f <= f1:
            return t0 + (t1 - t0) * (f - f0) / (f1 - f0)
    return KEYS[-1][1]

# ---- sound: speakers. Volume follows how many dots of that field are above / below the plane.
try: scene.audio_distance_model = "INVERSE_CLAMPED"
except Exception: pass
try: scene.sync_mode = "AUDIO_SYNC"
except Exception: pass
import aud
def sound_len(path):
    try:
        s = aud.Sound(path); return max(1.0, s.length / s.specs[0])
    except Exception: return 12.0
def speaker(name, path, loc, volume_at):
    snd = bpy.data.sounds.load(path, check_existing=True)
    L = int(sound_len(path) * FPS); start, made = 1, 0
    while start <= LOOP and made < 40:
        bpy.ops.object.speaker_add(location=loc)
        sp = bpy.context.active_object; sp.name = name + ("" if made == 0 else "_loop%d" % made)
        sp.data.sound = snd; sp.data.distance_reference = 3.0; sp.data.attenuation = 1.4
        st = sp.animation_data.nla_tracks[0].strips[0]; st.frame_end = start + L; st.frame_start = start
        for f in range(1, LOOP + 1, 12):
            sp.data.volume = volume_at(f); sp.data.keyframe_insert("volume", frame=f)
        put(sp); start += L; made += 1
    return made

n_sp = 0
VOICE_X = {"SOPRANO": -0.36, "ALTO": -0.12, "TENOR": 0.12, "BASS": 0.36}
for idx, cx in centers.items():
    vals = [t[idx] for t in TREES]
    above = lambda f, v=vals: sum(1 for s in v if s >= t_at(f)) / len(v)
    for voice, path in D["choir"].items():
        n_sp += speaker("sing_%d_%s" % (idx, voice.lower()), path, (cx + VOICE_X.get(voice, 0) * W, DEPTH, H * 0.8),
                        lambda f, a=above: 0.15 + 0.85 * a(f))
    if D["orch"]:
        n_sp += speaker("play_%d" % idx, D["orch"], (cx, 0.5, 0.4), lambda f, a=above: 0.1 + 0.6 * (1 - a(f)))

# ---- camera glides past the three fields, low and close, so you hear one model at a time
target = bpy.data.objects.new("look_here", None); col.objects.link(target)
cam_data = bpy.data.cameras.new("ThresholdCam"); cam_data.lens = 30
cam_data.dof.use_dof = True; cam_data.dof.focus_object = target; cam_data.dof.aperture_fstop = 8.0
cam = bpy.data.objects.new("ThresholdCam", cam_data); col.objects.link(cam)
c = cam.constraints.new("TRACK_TO"); c.target = target; c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"
xs = sorted(centers.values())
for f, x in ((1, xs[0]), (LOOP * 0.3, xs[0]), (LOOP * 0.45, xs[1]), (LOOP * 0.7, xs[1]), (LOOP * 0.85, xs[2]), (LOOP, xs[2])):
    cam.location = (x, -12.5, 4.2); cam.keyframe_insert("location", frame=int(f))
    target.location = (x, DEPTH * 0.45, 1.9); target.keyframe_insert("location", frame=int(f))
scene.camera = cam
scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
scene.frame_set(1)
result = {"trees": len(TREES), "fields": [n for _, n in FIELDS], "speakers": n_sp,
          "how_to_listen": "Numpad 0 for the camera, then press Space"}
'''


def send(code):
    for fmt in ("official", "community"):
        try:
            with socket.create_connection(("localhost", 9876), timeout=5) as sock:
                if fmt == "official":
                    sock.sendall((json.dumps({"type": "execute", "code": code, "strict_json": False}) + "\0").encode())
                else:
                    sock.sendall(json.dumps({"type": "execute_code", "params": {"code": code}}).encode())
                sock.settimeout(180)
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
                            json.loads(buf.decode()); break
                        except ValueError:
                            pass
            reply = buf.split(b"\0")[0].decode(errors="ignore")
            print(f"Blender ({fmt}):", reply[:800])
            if reply and "Unknown" not in reply:
                return True
        except Exception as e:  # noqa
            print(f"Blender ({fmt}) not reachable:", e)
    return False


def main():
    trees = collect()
    choir, orch = sounds()
    data = json.dumps({"trees": trees, "choir": choir, "orch": orch})
    code = SCENE.replace("__DATA__", data)
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    path = os.path.join(ROOT, "out", "blender_threshold_scene.py")
    open(path, "w", encoding="utf-8").write(code)
    print(f"{len(trees)} trees, {sum(t[0] for t in trees)} with a face a person sees. Script: {path}")
    send(code)


if __name__ == "__main__":
    main()
