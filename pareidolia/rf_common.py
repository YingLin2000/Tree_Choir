"""Shared RetinaFace helpers for the pareidolia experiment.

Uses the original RetinaFace code (biubug6/Pytorch_Retinaface, cloned into ext/)
so the plain model and the fine-tuned model run in exactly the same way.
"""
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RF_DIR = os.path.join(ROOT, "ext", "Pytorch_Retinaface")
sys.path.insert(0, RF_DIR)

from data import cfg_re50  # noqa: E402
from layers.functions.prior_box import PriorBox  # noqa: E402
from models.retinaface import RetinaFace  # noqa: E402
from utils.box_utils import decode  # noqa: E402
from utils.nms.py_cpu_nms import py_cpu_nms  # noqa: E402

PLAIN_WEIGHTS = os.path.join(RF_DIR, "weights", "Resnet50_Final.pth")
PAREIDOLIA_WEIGHTS = os.environ.get("PAREIDOLIA_WEIGHTS") or os.path.join(
    ROOT, "pareidolia", "weights", "Resnet50_pareidolia.pth")

# no ImageNet download: the full detector weights are loaded on top
CFG = dict(cfg_re50, pretrain=False)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_net(path, train=False):
    net = RetinaFace(cfg=CFG, phase="train" if train else "test")
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    net.load_state_dict(state, strict=True)
    net.to(DEVICE)
    if not train:
        net.eval()
    return net


@torch.no_grad()
def _detect_once(net, img_bgr, long_side):
    h0, w0 = img_bgr.shape[:2]
    s = long_side / max(h0, w0)
    img = cv2.resize(img_bgr, (round(w0 * s), round(h0 * s))).astype(np.float32)
    h, w = img.shape[:2]
    img -= (104, 117, 123)
    x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    loc, conf, _ = net(x)
    priors = PriorBox(CFG, image_size=(h, w)).forward().to(DEVICE)
    boxes = decode(loc.squeeze(0), priors, CFG["variance"])
    boxes = boxes * torch.tensor([w, h, w, h], device=DEVICE) / s
    scores = conf.squeeze(0)[:, 1]
    return boxes.cpu().numpy(), scores.cpu().numpy()


def detect(net, img_bgr, scales=(640, 1024), keep_thresh=0.02, nms=0.4):
    """Return an array of [x1, y1, x2, y2, score] in original pixels, best first."""
    all_b, all_s = [], []
    for ls in scales:
        b, sc = _detect_once(net, img_bgr, ls)
        all_b.append(b)
        all_s.append(sc)
    b = np.concatenate(all_b)
    sc = np.concatenate(all_s)
    keep = sc > keep_thresh
    dets = np.hstack([b[keep], sc[keep, None]]).astype(np.float32)
    if len(dets) == 0:
        return dets.reshape(0, 5)
    dets = dets[dets[:, 4].argsort()[::-1]][:2000]
    dets = dets[py_cpu_nms(dets, nms)]
    return dets


def iou(a, b):
    """IoU of two [x1, y1, x2, y2] boxes."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
