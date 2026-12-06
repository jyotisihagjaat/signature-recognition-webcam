"""
STEP 3 - Live signature recognition.

Run:  python 3_recognize.py
Camera ke green box mein signature wala page dikhao. Q dabake band karo.
"""

import os
from collections import Counter, deque

import cv2
import joblib
import numpy as np

import config
import utils


def main():
    if not os.path.exists(config.MODEL_PATH):
        print("Model nahi mila. Pehle 'python 2_train_model.py' chalao.")
        return

    data = joblib.load(config.MODEL_PATH)
    model = data["model"]
    classes = data["classes"]

    cap = utils.open_camera()
    history = deque(maxlen=config.SMOOTHING_FRAMES)
    print("Recognition chalu. Q dabake band karo.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame nahi mil raha.")
            break

        x1, y1, x2, y2 = utils.get_roi_box(frame)
        roi = frame[y1:y2, x1:x2]
        img64, ink = utils.extract_signature(roi)

        label, conf = None, 0.0
        if img64 is None:
            history.clear()
        else:
            feats = utils.compute_features(img64).reshape(1, -1)
            probs = model.predict_proba(feats)[0]
            best = int(np.argmax(probs))
            conf = float(probs[best])
            history.append(classes[best] if conf >= config.CONFIDENCE_THRESHOLD else "Unknown")
            label = Counter(history).most_common(1)[0][0]

        display = frame.copy()
        if label is None:
            color, text = (0, 165, 255), "Signature dikhao..."
        elif label == "Unknown":
            color, text = (0, 0, 255), "Unknown signature"
        else:
            color, text = (0, 255, 0), f"{label.replace('_', ' ')}  ({conf * 100:.0f}%)"

        cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)
        cv2.rectangle(display, (0, 0), (display.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(display, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        if img64 is not None:
            preview = cv2.cvtColor(cv2.resize(img64, (128, 128), interpolation=cv2.INTER_NEAREST),
                                   cv2.COLOR_GRAY2BGR)
            h, w = display.shape[:2]
            display[60:188, w - 138:w - 10] = preview

        cv2.imshow("Signature Recognition", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
