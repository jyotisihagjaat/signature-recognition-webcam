"""Shared settings for the Signature Recognition project."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "signature_model.joblib")
REPORT_PATH = os.path.join(MODEL_DIR, "training_report.txt")

# Folder names (no spaces). Key 1..9 = first nine, key 0 = tenth person.
PEOPLE = [
    "Isha",
    "Sapna",
    "Sneha",
    "Jyoti",
    "Kashvi",
    "Prerna",
    "Sneha_Sharma",
    "Samriti",
    "Anju",
    "Dakshita",
]

CAMERA_INDEX = 0          # laptop webcam = 0. External camera ho to 1 try karo.
IMG_SIZE = 64             # processed signature image size (64x64)
MIN_INK_PIXELS = 120      # isse kam ink ho to "no signature" maana jayega
CONFIDENCE_THRESHOLD = 0.45   # isse kam confidence = "Unknown"
SMOOTHING_FRAMES = 7      # last kitne frames ka vote lena hai
