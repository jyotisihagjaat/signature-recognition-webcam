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

BACKGROUND = "No_Signature"   # "kuch nahi / chehra / haath / kamra" class (key N)
ALL_CLASSES = PEOPLE + [BACKGROUND]

CAMERA_INDEX = 0          # laptop webcam = 0. External camera ho to 1 try karo.
IMG_W = 128               # processed signature image width
IMG_H = 64                # processed signature image height
MIN_INK_PIXELS = 120      # isse kam ink ho to "no signature" maana jayega
CONFIDENCE_THRESHOLD = 0.25   # averaged confidence isse kam = "Not sure"
MIN_MARGIN = 0.10             # pehle aur dusre naam ke beech kam se kam itna farak
SMOOTHING_FRAMES = 8          # last kitne frames ka average lena hai
MIN_FRAMES = 4                # result dikhane se pehle kam se kam itne frames chahiye
MIN_PAPER_FRACTION = 0.50     # box ka itna hissa "kagaz jaisa" (ek jaisa) hona chahiye
MAX_INK_FRACTION = 0.15       # isse zyada ink = signature nahi, kuch aur hai
MIN_SIGNATURE_WIDTH = 0.20    # signature box ki chaudai ka kam se kam itna ho, warna "paas lao"
