"""Helper functions: camera, ROI box, and signature preprocessing."""

import cv2
import numpy as np

import config

WORK_W, WORK_H = 400, 240   # ROI is resized to this size before processing
THR_LO, THR_HI, THR_FRAC = 45, 60, 0.5   # ink threshold limits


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


LAST_STATS = {"paper": 0.0, "ink": 0.0, "width": 0.0}   # debug display ke liye


def _remove_ruled_lines(ink):
    """Notebook ki lambi seedhi lines (thodi tirchi bhi) hata do, signature nahi."""
    lines = cv2.HoughLinesP(ink, 1, np.pi / 180, threshold=90,
                            minLineLength=int(WORK_W * 0.55), maxLineGap=14)
    out = ink.copy()
    if lines is None:
        return out
    for x1, y1, x2, y2 in np.array(lines).reshape(-1, 4):
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 12 or angle > 168 or 78 < angle < 102:   # almost horizontal / vertical
            cv2.line(out, (x1, y1), (x2, y2), 0, 5)
    return out


def _clean_components(ink, drop_border):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    clean = np.zeros_like(ink)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches = x <= 1 or y <= 1 or (x + w) >= WORK_W - 1 or (y + h) >= WORK_H - 1
        if area < 12:
            continue
        if drop_border and touches:
            continue
        if touches and area > WORK_W * WORK_H * 0.08:   # bahut bada blob = paper edge / shadow
            continue
        clean[labels == i] = 255
    return clean


def extract_signature(roi_bgr):
    """
    Take the cropped camera box and return (img, ink_mask).

    img      : IMG_H x IMG_W uint8 image, white ink on black, centered, aspect ratio preserved.
    ink_mask : cleaned ink mask (for showing a preview).
    Returns (None, ink_mask) when no signature is found.
    """
    roi = cv2.resize(roi_bgr, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Paper (background) brightness estimate, then keep pixels clearly darker than it.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    diff = cv2.subtract(background, gray)

    # Kya samne kagaz hai? Kagaz ka background lagbhag ek jaisa aur chamakdaar hota hai.
    # Kamra, chehra, baal etc. mein brightness bahut alag-alag hoti hai.
    med = float(np.median(background))
    paper_frac = float(np.mean(np.abs(background.astype(np.float32) - med) < 45))
    LAST_STATS.update(paper=paper_frac, ink=0.0, width=0.0)
    if med < 80 or paper_frac < config.MIN_PAPER_FRACTION:
        return None, np.zeros((WORK_H, WORK_W), np.uint8)

    # Threshold apne aap pen ki darkness ke hisaab se adjust hota hai.
    strong = float(np.percentile(diff, 99.9))
    thr = float(np.clip(THR_FRAC * strong, THR_LO, THR_HI))
    ink = (diff > thr).astype(np.uint8) * 255

    ink = _remove_ruled_lines(ink)
    clean = _clean_components(ink, drop_border=True)
    if cv2.countNonZero(clean) < config.MIN_INK_PIXELS:
        # Retry: signature ne border ko chhua ho sakta hai
        clean = _clean_components(ink, drop_border=False)
    if cv2.countNonZero(clean) < config.MIN_INK_PIXELS:
        return None, clean

    ink_frac = cv2.countNonZero(clean) / float(WORK_W * WORK_H)
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(clean))
    LAST_STATS.update(ink=ink_frac, width=w / float(WORK_W))
    if ink_frac > config.MAX_INK_FRACTION:
        return None, clean

    # Tight crop around the ink
    crop = clean[y:y + h, x:x + w]
    crop = cv2.dilate(crop, np.ones((3, 3), np.uint8))      # patli strokes ko mota karo

    # Fit inside IMG_W x IMG_H keeping the aspect ratio (lambai ka farak bacha rehta hai)
    margin = 0.08
    avail_w, avail_h = config.IMG_W * (1 - 2 * margin), config.IMG_H * (1 - 2 * margin)
    scale = min(avail_w / crop.shape[1], avail_h / crop.shape[0])
    new_w = max(1, int(round(crop.shape[1] * scale)))
    new_h = max(1, int(round(crop.shape[0] * scale)))
    small = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    img = np.zeros((config.IMG_H, config.IMG_W), dtype=np.uint8)
    oy = (config.IMG_H - new_h) // 2
    ox = (config.IMG_W - new_w) // 2
    img[oy:oy + new_h, ox:ox + new_w] = small
    return img, clean


def make_hog():
    """HOG feature extractor for IMG_W x IMG_H images."""
    return cv2.HOGDescriptor((config.IMG_W, config.IMG_H), (16, 16), (8, 8), (8, 8), 9)


_HOG = None


def compute_features(img64):
    """Convert a processed image into a 1-D feature vector."""
    global _HOG
    if _HOG is None:
        _HOG = make_hog()
    return _HOG.compute(img64).flatten().astype(np.float32)
