"""Fixed optical front ends. All inputs are RGB bytes. Coordinates in image pixels."""

import math

import cv2
import numpy as np

K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def room_frame(rgb):
    # Find the peak of the moving colored spot, then localize at subpixel scale.
    r, g, _ = cv2.split(rgb)
    a = cv2.subtract(r, g)
    _, _, _, (x, y) = cv2.minMaxLoc(a)
    x0, y0 = max(x - 10, 0), max(y - 10, 0)
    m = cv2.moments(a[y0 : y + 11, x0 : x + 11])
    return [x0 + m["m10"] / max(1, m["m00"]), y0 + m["m01"] / max(1, m["m00"])]


def push_frame(rgb, edge=False):
    # Separate the saturated blue spot and desaturated blue-gray foreground.
    # No per-frame background, state or coordinates are supplied.
    r, g, b = cv2.split(rgb)
    chroma = cv2.subtract(b, r)
    am = cv2.bitwise_and(cv2.inRange(chroma, 70, 255), cv2.inRange(r, 0, 142))
    am = cv2.morphologyEx(am, cv2.MORPH_OPEN, K3)
    bm = cv2.bitwise_and(
        cv2.inRange(rgb, (96, 100, 106), (184, 195, 229)), cv2.inRange(chroma, 0, 66)
    )
    bm = cv2.morphologyEx(bm, cv2.MORPH_OPEN, K3)
    ma = cv2.moments(am, binaryImage=True)
    mb = cv2.moments(bm, binaryImage=True)
    if mb["m00"] < 40:
        return [float("nan")] * 6
    if ma["m00"] < 4:
        x = y = float("nan")
    else:
        x, y = ma["m10"] / ma["m00"], ma["m01"] / ma["m00"]
        if edge and ma["m00"] < 118:
            # The outer rim can erase a circular cap. Use the visible
            # extremum and measured radius to reconstruct an edge center.
            bx, by, w, h = cv2.boundingRect(am)
            if x < 9.0 or x > 214.0:
                x = bx + w - 1 - 6 if x < 9.0 else bx + 6
            if y < 9.0 or y > 214.0:
                y = by + h - 1 - 6 if y < 9.0 else by + 6
    u, v = mb["m10"] / mb["m00"], mb["m01"] / mb["m00"]
    # Complex moments of a rigid shape transform by exp(i*k*theta). Use
    # the second harmonic to choose among the three roots of the third.
    m2 = complex(mb["mu20"] - mb["mu02"], 2 * mb["mu11"])
    m3 = complex(mb["mu30"] - 3 * mb["mu12"], 3 * mb["mu21"] - mb["mu03"])
    a = math.atan2(m3.real, -m3.imag) / 3.0
    ref = math.atan2(-m2.imag, -m2.real)
    phi = min(
        (a, a + 2 * math.pi / 3, a - 2 * math.pi / 3),
        key=lambda t: abs(math.remainder(2 * t - ref, 2 * math.pi)),
    )
    return [x, y, u, v, math.cos(phi), math.sin(phi)]


def reach_frame(im):
    # Bright ridge gives the shoulder direction. The orange fingertip and
    # the projected arm length give the second direction.
    r, g, b = cv2.split(im)
    y, x = np.nonzero(cv2.inRange(im, (227, 223, 40), (255, 255, 253)))
    x = x.astype(np.float32) - 111.5
    y = 111.5 - y.astype(np.float32)
    r2 = x * x + y * y

    def angle(mask):
        return math.atan2(y[mask].sum(), x[mask].sum())

    a = angle(r2 < 11**2)
    for l, w in ((22, 3.2), (36, 2.2)):
        s, c = math.sin(a), math.cos(a)
        a = angle((r2 < l * l) & (abs(x * s - y * c) < w) & (x * c + y * s > 0))
    y, x = np.nonzero(r[71:153, 71:153] > 95)
    mass = (r[y + 71, x + 71].astype(np.float32) - 74).clip(min=0)
    x = x.astype(np.float32) - 40.5
    y = 40.5 - y.astype(np.float32)
    s, c = math.sin(a), math.cos(a)
    along = x * c + y * s
    mask = (abs(x * s - y * c) < 4.5) & (along >= 5) & (along < 37)
    wt = mass * along * mask
    a0 = a
    a = math.atan2(y @ wt, x @ wt)
    rg = cv2.subtract(r, g)
    m = cv2.inRange(rg, 80, 255)
    _, _, _, loc = cv2.minMaxLoc(cv2.boxFilter(m, cv2.CV_32F, (5, 5), normalize=False))
    xx, yy = loc
    u, v = xx - 111.5, 111.5 - yy
    x0 = xx - 4
    y0 = yy - 4
    field = cv2.subtract(r[y0 : yy + 5, x0 : xx + 5], 76)
    z = cv2.moments(field)
    if z["m00"] > 0:
        u = x0 - 111.5 + z["m10"] / z["m00"]
        v = 111.5 - y0 - z["m01"] / z["m00"]
    w = math.atan2(v - 43.9 * math.sin(a), u - 43.9 * math.cos(a))
    if abs(math.remainder(w - a, math.tau)) > 2.0:
        a = a0
        w = math.atan2(v - 43.9 * math.sin(a), u - 43.9 * math.cos(a))
    return [a, math.remainder(w - a, math.tau)]


def observe(task, frames):
    fn = {
        "tworoom": room_frame,
        "pusht": push_frame,
        "push_edge": lambda im: push_frame(im, True),
        "reacher": reach_frame,
    }[task]
    return np.array([fn(im) for im in frames], dtype=np.float32)
