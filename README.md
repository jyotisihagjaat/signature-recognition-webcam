# ✍️ Signature Recognition using Webcam (Python + OpenCV)

A real-time signature recognition system. Show a handwritten signature to the webcam
and the program tells **whose signature it is**.

The dataset is captured with the same webcam, the model is trained on it, and the
live camera feed is used for recognition.

## How it works

1. **Capture** – a green box on the webcam feed marks where the signature page goes.
2. **Preprocess** – the ink is separated from the paper (background removal + adaptive thresholding),
   notebook ruled lines and noise are removed, and the signature is cropped, centered and resized
   to 128x64 while keeping its aspect ratio.
3. **Features** – HOG (Histogram of Oriented Gradients) describes the stroke shapes.
4. **Classifier** – an RBF-kernel SVM (with probability calibration) predicts the person.
   Training uses data augmentation (small rotation, scale, shift, pen thickness).
5. **Live recognition** – predictions are smoothed over the last few frames to avoid flicker.

## Project structure

```
signature-recognition/
├── config.py            # names, camera index, thresholds
├── utils.py             # camera + signature preprocessing
├── 1_collect_data.py    # step 1: capture signature photos
├── 2_train_model.py     # step 2: train the model
├── 3_recognize.py       # step 3: live recognition
├── requirements.txt
├── dataset/             # captured photos (git-ignored)
└── model/               # trained model (git-ignored)
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python 1_collect_data.py   # collect photos
python 2_train_model.py    # train
python 3_recognize.py      # recognize live
```

### Step 1 – Collect data
- Keys **1–9, 0** select the person (`1` = first name in `config.PEOPLE`, `0` = tenth).
- **N** selects the special `No_Signature` class. Use it when the box turns green but there is *no* signature (your face, hand, empty paper, the room), so the model learns to say "no signature" instead of guessing a name. Take ~80 photos of such scenes.
- **SPACE** saves one photo, **A** toggles auto-capture, **Q** quits.
- Aim for **50–100 photos per person**, with slightly different angle, distance and lighting.

### Step 2 – Train
Prints the accuracy (overall and per person) on unseen photos and saves the model to `model/`.
It also writes `model/what_model_sees.png`, a picture of how the model sees each person's signature - open it to verify that the preprocessing looks clean.

### Step 3 – Recognize
Show a signature inside the green box. The name and confidence appear on top.

## Tips for best accuracy
- Use a **dark pen** (black/blue) on plain or lightly ruled paper.
- Keep the whole signature **inside the green box**, with some empty space around it.
- Good, even lighting; avoid shadows and glare on the page.
- Each person's signature should look clearly different from the others.
- Take photos in the same kind of conditions you will use during recognition.

## Troubleshooting
- **"Signature dikhao..." stays on screen** - ink is not detected. Use a darker pen, better light, and keep the signature away from the box border.
- **A name appears when nothing is shown** - collect `No_Signature` photos (key `N`) and retrain.
- **"Thoda paas lao"** - the signature is too small in the box; bring the page closer.
- **"Not sure (best guess ...)"** - the model's confidence is low. Collect more photos for that person and retrain.
- **Low accuracy** - open `model/what_model_sees.png`. If signatures look broken, cut off, or full of lines, fix lighting/pen and re-capture. Signatures of different people must look clearly different.

## Limitations
- It is a closed-set classifier: it only knows the people it was trained on, and an unseen
  signature may still be matched to the closest person.
- Not meant for security or legal verification – this is a learning/portfolio project.

## Customize
Edit the names in `config.PEOPLE` to add or change people, then collect data and retrain.

## Tech stack
Python · OpenCV · NumPy · scikit-learn
