"""
STEP 2 - Collected photos se model train karo.

Run:  python 2_train_model.py
"""

import os
import random

import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
import utils

AUGMENT_COPIES = 5   # har training image ki itni extra variations banengi
random.seed(42)
np.random.seed(42)


def augment(img):
    """Random small rotation / scale / shift / thickness change."""
    w, h = config.IMG_W, config.IMG_H
    angle = random.uniform(-8, 8)
    scale = random.uniform(0.9, 1.08)
    tx, ty = random.uniform(-4, 4), random.uniform(-2, 2)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    r = random.random()
    if r < 0.25:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8))
    elif r < 0.45:
        out = cv2.erode(out, np.ones((2, 2), np.uint8))
    return out


def save_montage(images, labels):
    """Har person ki 8 processed images ek picture mein - dekho model ko kya dikh raha hai."""
    rows = []
    for name in config.ALL_CLASSES:
        imgs = [im for im, lab in zip(images, labels) if lab == name]
        picks = imgs[:: max(1, len(imgs) // 8)][:8] if imgs else []
        row = np.zeros((config.IMG_H + 4, (config.IMG_W + 4) * 8 + 150), np.uint8)
        for i, im in enumerate(picks):
            x = 150 + i * (config.IMG_W + 4)
            row[2:2 + config.IMG_H, x:x + config.IMG_W] = im
        cv2.putText(row, name.replace("_", " "), (4, config.IMG_H // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, 200, 1)
        rows.append(row)
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    path = os.path.join(config.MODEL_DIR, "what_model_sees.png")
    cv2.imwrite(path, np.vstack(rows))
    return path


def load_dataset():
    images, labels, skipped = [], [], 0
    for name in config.ALL_CLASSES:
        folder = os.path.join(config.DATASET_DIR, name)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            roi = cv2.imread(os.path.join(folder, f))
            if roi is None:
                skipped += 1
                continue
            img, _ = utils.extract_signature(roi)
            if img is None:
                skipped += 1
                continue
            images.append(img)
            labels.append(name)
    return images, labels, skipped


def to_features(images, labels, augment_copies):
    X, y = [], []
    for img, lab in zip(images, labels):
        X.append(utils.compute_features(img))
        y.append(lab)
        for _ in range(augment_copies):
            X.append(utils.compute_features(augment(img)))
            y.append(lab)
    return np.array(X), np.array(y)


def main():
    images, labels, skipped = load_dataset()
    if not images:
        print("Dataset khali hai. Pehle 'python 1_collect_data.py' chalao.")
        return

    montage = save_montage(images, labels)
    print(f"Model ko signatures aise dikh rahe hain (check karo): {montage}\n")
    counts = {p: labels.count(p) for p in config.ALL_CLASSES}
    print("Images per person (usable):")
    for p, c in counts.items():
        print(f"  {p:14s}: {c}")
    if skipped:
        print(f"({skipped} images skip hui kyunki signature detect nahi hua)")

    present = [p for p, c in counts.items() if c > 0]
    too_few = [p for p in present if counts[p] < 10]
    if len(present) < 2:
        print("Kam se kam 2 logo ke signatures chahiye.")
        return
    if too_few:
        print("\nWARNING: In logo ki photos bahut kam hain (kam se kam 30-50 lo):", ", ".join(too_few))
    missing = [p for p in config.PEOPLE if counts[p] == 0]
    if counts[config.BACKGROUND] == 0:
        print("\nTIP: 'No_Signature' ki photos nahi hain. Jab signature na ho tab bhi naam na aaye,\n     isliye 1_collect_data.py mein N dabake chehra/haath/khali kagaz ki ~80 photos lo.")
    if missing:
        print("NOTE: In logo ka data nahi mila, model unhe nahi pehchanega:", ", ".join(missing))

    # --- honest test: split BEFORE augmentation ---
    can_split = all(counts[p] >= 5 for p in present)
    report_lines = []
    if can_split:
        tr_i, te_i, tr_l, te_l = train_test_split(
            images, labels, test_size=0.2, random_state=42, stratify=labels)
        X_tr, y_tr = to_features(tr_i, tr_l, AUGMENT_COPIES)
        X_te, y_te = to_features(te_i, te_l, 0)
        model = make_pipeline(StandardScaler(), PCA(n_components=min(150, len(X_tr) - 1), random_state=42),
                              SVC(kernel="rbf", C=10, gamma="scale"))
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        acc = float(np.mean(pred == y_te))
        report_lines.append(f"Test accuracy (unseen photos): {acc * 100:.2f}%\n")
        report_lines.append(classification_report(y_te, pred, zero_division=0))
        report_lines.append("Confusion matrix (rows=actual, cols=predicted):")
        report_lines.append(str(sorted(set(y_te))))
        report_lines.append(str(confusion_matrix(y_te, pred, labels=sorted(set(y_te)))))
        print(f"\nTest accuracy on unseen photos: {acc * 100:.2f}%")
        print("Har person ki accuracy:")
        y_te_arr = np.array(y_te)
        for p in sorted(set(y_te)):
            mask = y_te_arr == p
            print(f"  {p:14s}: {np.mean(pred[mask] == p) * 100:5.1f}%")
        if acc < 0.85:
            print("Accuracy kam hai -> aur photos lo (alag angle/light mein) aur signatures clearly alag rakho.")
    else:
        print("\nTest split skip (kuch logo ki photos 5 se kam). Final model phir bhi train hoga.")

    # --- final model on ALL data ---
    X, y = to_features(images, labels, AUGMENT_COPIES)
    # CalibratedClassifierCV se SVM ko probability (confidence %) milti hai
    final = make_pipeline(
        StandardScaler(),
        PCA(n_components=min(150, len(X) - 1), random_state=42),   # training tez
        CalibratedClassifierCV(SVC(kernel="rbf", C=10, gamma="scale"),
                               method="sigmoid", cv=3, ensemble=False))
    final.fit(X, y)

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    joblib.dump({"model": final, "classes": [str(c) for c in final.classes_]}, config.MODEL_PATH)
    with open(config.REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(report_lines) if report_lines else "No test split performed.")
    print(f"\nModel save ho gaya: {config.MODEL_PATH}")
    print("Ab chalao: python 3_recognize.py")


if __name__ == "__main__":
    main()
