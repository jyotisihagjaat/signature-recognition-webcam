# ✍️ Signature Recognition using Webcam (Python + OpenCV)

A real-time signature recognition system. Show a handwritten signature to the webcam
and the program tells **whose signature it is**.

The dataset is captured with the same webcam, the model is trained on it, and the
live camera feed is used for recognition.

## How it works

1. **Capture** – a green box on the webcam feed marks where the signature page goes.
2. **Preprocess** – the ink is separated from the paper (background removal + thresholding),
   noise is cleaned, and the signature is cropped, centered and resized to 64x64.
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
- **SPACE** saves one photo, **A** toggles auto-capture, **Q** quits.
- Aim for **50–100 photos per person**, with slightly different angle, distance and lighting.

### Step 2 – Train
Prints the accuracy on unseen photos and saves the model to `model/`.

### Step 3 – Recognize
Show a signature inside the green box. The name and confidence appear on top.

## Tips for best accuracy
- Use a **dark pen** (black/blue) on plain or lightly ruled paper.
- Keep the whole signature **inside the green box**, with some empty space around it.
- Good, even lighting; avoid shadows and glare on the page.
- Each person's signature should look clearly different from the others.
- Take photos in the same kind of conditions you will use during recognition.

## Limitations
- It is a closed-set classifier: it only knows the people it was trained on, and an unseen
  signature may still be matched to the closest person.
- Not meant for security or legal verification – this is a learning/portfolio project.

## Customize
Edit the names in `config.PEOPLE` to add or change people, then collect data and retrain.

## Tech stack
Python · OpenCV · NumPy · scikit-learn
