"""Shape tidying: turn a rough freehand stroke into a clean geometric shape.

classify_shape() looks at one stroke (a list of (x, y) points) and returns a
Shape describing the clean version, or None to keep the stroke freehand.

* open stroke, close to its chord                -> line
* closed stroke that fits an ellipse closely    -> circle or ellipse
* closed stroke with 3 / 4 / 5-6 corners         -> triangle / rectangle / polygon
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

MIN_POINTS = 6
MIN_LENGTH = 40          # px; shorter strokes are dots or ticks, left alone
CLOSED_GAP = 0.2         # start-end gap / stroke length below which a stroke is closed
LINE_DEVIATION = 0.08    # max distance from the chord / chord length for a line
CIRCULARITY_ROUND = 0.85 # 4*pi*area / perimeter^2 (1.0 for a perfect circle)
ELLIPSE_FIT_ERROR = 0.07 # mean |r - 1| of the points in the fitted ellipse's unit frame
CIRCLE_AXIS_RATIO = 0.8  # minor / major axis above which an ellipse is drawn as a circle
RECT_FILL = 0.8          # stroke area / min-area-rect area for a rectangle
AXIS_SNAP_DEG = 10       # rectangles this close to level are drawn axis-aligned


@dataclass
class Shape:
    kind: str            # line | circle | ellipse | triangle | rectangle | polygon
    params: dict

    def draw(self, img, color, thickness):
        p = self.params
        aa = cv2.LINE_AA
        if self.kind == "line":
            cv2.line(img, p["start"], p["end"], color, thickness, aa)
        elif self.kind == "circle":
            cv2.circle(img, p["center"], p["radius"], color, thickness, aa)
        elif self.kind == "ellipse":
            cv2.ellipse(img, p["center"], p["axes"], p["angle"], 0, 360, color, thickness, aa)
        else:
            pts = np.array(p["points"], np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], True, color, thickness, aa)


def _stroke_length(pts):
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def _line(pts, length):
    start, end = pts[0], pts[-1]
    chord = float(np.linalg.norm(end - start))
    if chord < 0.7 * length or chord < MIN_LENGTH:
        return None
    direction = (end - start) / chord
    offsets = pts - start
    deviation = np.abs(offsets[:, 0] * direction[1] - offsets[:, 1] * direction[0])
    if deviation.max() > LINE_DEVIATION * chord:
        return None
    return Shape("line", {"start": tuple(int(v) for v in start), "end": tuple(int(v) for v in end)})


def ellipse_fit_error(pts, ellipse):
    """Mean radial deviation of the points from the ellipse, as a fraction of its size."""
    (cx, cy), (w, h), angle = ellipse
    if w <= 0 or h <= 0:
        return math.inf
    theta = math.radians(angle)
    d = pts - (cx, cy)
    x = d[:, 0] * math.cos(theta) + d[:, 1] * math.sin(theta)
    y = -d[:, 0] * math.sin(theta) + d[:, 1] * math.cos(theta)
    r = np.sqrt((x / (w / 2)) ** 2 + (y / (h / 2)) ** 2)
    return float(np.abs(r - 1).mean())


def _closed_shape(pts, length):
    contour = pts.astype(np.float32).reshape(-1, 1, 2)
    area = abs(cv2.contourArea(contour))
    if area < 200:
        return None
    circularity = 4 * math.pi * area / (length ** 2)
    corners = cv2.approxPolyDP(contour, 0.04 * length, True).reshape(-1, 2)

    ellipse = cv2.fitEllipse(contour) if len(pts) >= 5 else None
    round_enough = circularity >= CIRCULARITY_ROUND or (
        ellipse is not None and len(corners) != 3 and ellipse_fit_error(pts, ellipse) <= ELLIPSE_FIT_ERROR)
    if ellipse is not None and round_enough:
        (cx, cy), (w, h), angle = ellipse
        major, minor = max(w, h), min(w, h)
        if minor <= 0:
            return None
        center = (int(round(cx)), int(round(cy)))
        if minor / major >= CIRCLE_AXIS_RATIO:
            radius = int(round(np.linalg.norm(pts - (cx, cy), axis=1).mean()))
            return Shape("circle", {"center": center, "radius": radius})
        return Shape("ellipse", {"center": center, "axes": (int(w / 2), int(h / 2)), "angle": angle})

    if len(corners) == 3:
        return Shape("triangle", {"points": [tuple(int(v) for v in c) for c in corners]})

    if len(corners) == 4:
        rect = cv2.minAreaRect(contour)
        (w, h) = rect[1]
        if w * h > 0 and area / (w * h) >= RECT_FILL:
            angle = rect[2] % 90
            if min(angle, 90 - angle) <= AXIS_SNAP_DEG:
                x, y, bw, bh = cv2.boundingRect(contour)
                box = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
            else:
                box = [tuple(int(round(v)) for v in c) for c in cv2.boxPoints(rect)]
            return Shape("rectangle", {"points": box})
        return Shape("polygon", {"points": [tuple(int(v) for v in c) for c in corners]})

    if 5 <= len(corners) <= 6:
        return Shape("polygon", {"points": [tuple(int(v) for v in c) for c in corners]})
    return None


def classify_shape(points):
    """Return the clean Shape for a freehand stroke, or None to keep it as drawn."""
    if len(points) < MIN_POINTS:
        return None
    pts = np.asarray(points, dtype=np.float64)
    length = _stroke_length(pts)
    if length < MIN_LENGTH:
        return None
    gap = float(np.linalg.norm(pts[-1] - pts[0]))
    if gap > CLOSED_GAP * length:
        return _line(pts, length)
    return _closed_shape(pts, length)
