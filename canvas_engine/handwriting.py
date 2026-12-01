"""Air-writing recognition: strokes written in the air -> a character.

Training-free template matching on point clouds (in the spirit of the $P
gesture recognizer, Vatavu, Anthony & Wobbrock 2012):

1. The strokes of one character are drawn as 1-px lines and the drawn pixels
   are reduced to N evenly spread points (farthest-point sampling).
2. The cloud is centred and scaled to a unit box (aspect ratio kept).
3. It is compared with template clouds by symmetric Chamfer distance; the
   closest template wins.

Templates for A-Z and 0-9 are rendered from OpenCV's single-stroke Hershey
fonts at a few slants, so nothing has to be downloaded or trained. Corrections
made by the user are stored as extra templates (see Recognizer.learn), which
adapts the recognizer to that person's handwriting.
"""

import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
N_POINTS = 48
RASTER_SIZE = 128
FONTS = (
    (cv2.FONT_HERSHEY_SIMPLEX, 3.0),
    (cv2.FONT_HERSHEY_PLAIN, 6.0),
    (cv2.FONT_HERSHEY_SIMPLEX | cv2.FONT_ITALIC, 3.0),
)
ANGLES = (-8, 0, 8)


def farthest_point_sample(points, n=N_POINTS):
    """Pick n points spread evenly over the set (deterministic)."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= n:
        reps = int(np.ceil(n / max(len(pts), 1)))
        return np.tile(pts, (reps, 1))[:n]
    order = np.lexsort((pts[:, 0], pts[:, 1]))  # start at the top-left-most pixel
    chosen = [order[0]]
    dist = np.linalg.norm(pts - pts[order[0]], axis=1)
    for _ in range(n - 1):
        idx = int(np.argmax(dist))
        chosen.append(idx)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[idx], axis=1))
    return pts[chosen]


def normalize(cloud):
    cloud = np.asarray(cloud, dtype=np.float64)
    cloud = cloud - cloud.mean(axis=0)
    scale = np.ptp(cloud, axis=0).max()
    return cloud / scale if scale > 0 else cloud


def cloud_from_mask(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 2:
        return None
    return normalize(farthest_point_sample(np.column_stack((xs, ys))))


def rasterize_strokes(strokes, size=RASTER_SIZE, margin=8):
    """Draw strokes (lists of (x, y)) as 1-px lines, fitted into a square image."""
    strokes = [np.asarray(s, dtype=np.float64) for s in strokes if len(s) > 0]
    img = np.zeros((size, size), np.uint8)
    if not strokes:
        return img
    allpts = np.vstack(strokes)
    lo = allpts.min(axis=0)
    extent = max(np.ptp(allpts, axis=0).max(), 1.0)
    scale = (size - 2 * margin) / extent
    for s in strokes:
        pts = np.round((s - lo) * scale + margin).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) == 1:
            cv2.circle(img, tuple(pts[0, 0]), 1, 255, -1)
        else:
            cv2.polylines(img, [pts], False, 255, 1)
    return img


def cloud_from_strokes(strokes):
    return cloud_from_mask(rasterize_strokes(strokes))


def glyph_mask(char, font, scale, angle=0.0, size=220):
    img = np.zeros((size, size), np.uint8)
    (w, h), _ = cv2.getTextSize(char, font, scale, 1)
    cv2.putText(img, char, ((size - w) // 2, (size + h) // 2), font, scale, 255, 1, cv2.LINE_8)
    if angle:
        m = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_NEAREST)
    return img


def chamfer_distances(query, templates):
    """Symmetric mean nearest-neighbour distance from query (N,2) to each template (K,N,2)."""
    d = np.linalg.norm(templates[:, :, None, :] - query[None, None, :, :], axis=3)
    return d.min(axis=2).mean(axis=1) + d.min(axis=1).mean(axis=1)


@dataclass
class Recognition:
    label: str
    confidence: float     # 0..1, how clearly the best label beat the runner-up
    alternatives: list    # [(label, distance), ...] best first


class Recognizer:
    def __init__(self, user_file=None, alphabet=ALPHABET):
        self.user_file = user_file
        self.alphabet = alphabet
        self.labels = []
        clouds = []
        for ch in alphabet:
            for font, scale in FONTS:
                for angle in ANGLES:
                    cloud = cloud_from_mask(glyph_mask(ch, font, scale, angle))
                    if cloud is not None:
                        self.labels.append(ch)
                        clouds.append(cloud)
        self.user_samples = self._load_user_samples()
        for label, samples in self.user_samples.items():
            for cloud in samples:
                self.labels.append(label)
                clouds.append(np.asarray(cloud))
        self.templates = np.stack(clouds)

    def _load_user_samples(self):
        if not self.user_file or not os.path.exists(self.user_file):
            return {}
        try:
            with open(self.user_file, encoding="utf-8") as fh:
                data = json.load(fh)
            return {k: [list(map(tuple, c)) for c in v] for k, v in data.items() if k in self.alphabet}
        except (OSError, ValueError, TypeError):
            return {}

    def recognize(self, strokes):
        cloud = cloud_from_strokes(strokes)
        if cloud is None:
            return None
        dist = chamfer_distances(cloud, self.templates)
        best = {}
        for label, d in zip(self.labels, dist):
            if d < best.get(label, np.inf):
                best[label] = float(d)
        ranked = sorted(best.items(), key=lambda kv: kv[1])
        top, runner_up = ranked[0], ranked[1] if len(ranked) > 1 else (None, np.inf)
        confidence = 1.0 - top[1] / runner_up[1] if runner_up[1] > 0 else 1.0
        return Recognition(top[0], float(max(0.0, confidence)), ranked[:5])

    def learn(self, label, strokes):
        """Add the strokes as a template for label and persist it."""
        label = label.upper()
        if label not in self.alphabet:
            return False
        cloud = cloud_from_strokes(strokes)
        if cloud is None:
            return False
        self.labels.append(label)
        self.templates = np.concatenate([self.templates, cloud[None]], axis=0)
        self.user_samples.setdefault(label, []).append([tuple(map(float, p)) for p in cloud])
        if self.user_file:
            os.makedirs(os.path.dirname(os.path.abspath(self.user_file)), exist_ok=True)
            with open(self.user_file, "w", encoding="utf-8") as fh:
                json.dump(self.user_samples, fh)
        return True
