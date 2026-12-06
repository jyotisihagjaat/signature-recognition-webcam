"""Helper functions: camera, ROI box, and signature preprocessing."""

import cv2
import numpy as np

import config

WORK_W, WORK_H = 400, 240   # ROI is resized to this size before processing


def open_camera():
    """Open the webcam. Tries a few backends so it works on Windows/Mac/Linux."""
    for backend in (None, getattr(cv2, "CAP_DSHOW", None), getattr(cv2, "CAP_MSMF", None)):
        cap = cv2.VideoCapture(config.CAMERA_INDEX) if backend is None \
            else cv2.VideoCapture(config.CAMERA_INDEX, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    raise RuntimeError(
        "Camera open nahi hua. Check karo ki koi aur app camera use na kar rahi ho, "
        "ya config.py mein CAMERA_INDEX ko 1 karke try karo."
    )


def get_roi_box(frame):
    """Return (x1, y1, x2, y2) of the centered box where the signature is shown."""
    h, w = frame.shape[:2]
    bw, bh = int(w * 0.60), int(h * 0.45)
    x1, y1 = (w - bw) // 2, (h - bh) // 2
    return x1, y1, x1 + bw, y1 + bh


def extract_signature(roi_bgr):
    """
    Take the cropped camera box and return (img64, ink_mask).

    img64    : 64x64 uint8 image, white ink on black, centered and scaled.
    ink_mask : cleaned ink mask (for showing a preview).
    Returns (None, ink_mask) when no signature is found.
    """
    roi = cv2.resize(roi_bgr, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Estimate the paper (background) brightness, then keep only pixels clearly darker.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    diff = cv2.subtract(background, gray)
    ink = (diff > 55).astype(np.uint8) * 255

    # Remove tiny noise dots and anything touching the box border (paper edge, shadows).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    clean = np.zeros_like(ink)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches_border = x <= 1 or y <= 1 or (x + w) >= WORK_W - 1 or (y + h) >= WORK_H - 1
        if area < 12 or touches_border:
            continue
        clean[labels == i] = 255

    if cv2.countNonZero(clean) < config.MIN_INK_PIXELS:
        return None, clean

    # Crop tightly around the ink, make it square, resize.
    points = cv2.findNonZero(clean)
    x, y, w, h = cv2.boundingRect(points)
    crop = clean[y:y + h, x:x + w]

    side = max(w, h)
    pad = int(side * 0.12) + 2
    canvas = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.uint8)
    oy = pad + (side - h) // 2
    ox = pad + (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = crop

    img = cv2.resize(canvas, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)
    return img, clean


def make_hog():
    """HOG feature extractor for 64x64 images."""
    s = config.IMG_SIZE
    return cv2.HOGDescriptor((s, s), (16, 16), (8, 8), (8, 8), 9)


_HOG = None


def compute_features(img64):
    """Convert a 64x64 processed image into a 1-D feature vector."""
    global _HOG
    if _HOG is None:
        _HOG = make_hog()
    return _HOG.compute(img64).flatten().astype(np.float32)
