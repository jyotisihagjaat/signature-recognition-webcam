"""
STEP 3 - Live signature recognition.

Run:  python 3_recognize.py
Camera ke green box mein signature wala page dikhao. Q dabake band karo.
"""

import os
from collections import deque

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
    history = deque(maxlen=config.SMOOTHING_FRAMES)   # last frames ki probabilities
    print("Recognition chalu. Q dabake band karo.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame nahi mil raha.")
            break

        x1, y1, x2, y2 = utils.get_roi_box(frame)
        roi = frame[y1:y2, x1:x2]
        img, ink = utils.extract_signature(roi)
        stats = dict(utils.LAST_STATS)

        color, text, sub = (0, 165, 255), "Signature dikhao...", ""

        if img is None:
            history.clear()
        elif stats["width"] < config.MIN_SIGNATURE_WIDTH:
            history.clear()
            color, text = (0, 165, 255), "Thoda paas lao (signature chhota hai)"
        else:
            feats = utils.compute_features(img).reshape(1, -1)
            history.append(model.predict_proba(feats)[0])

            if len(history) < config.MIN_FRAMES:
                color, text = (255, 255, 0), "Detecting..."
            else:
                avg = np.mean(history, axis=0)
                order = np.argsort(avg)[::-1]
                best, second = int(order[0]), int(order[1])
                conf = float(avg[best])
                margin = conf - float(avg[second])
                best_name = classes[best]

                if best_name == config.BACKGROUND:
                    color, text = (160, 160, 160), "Koi signature nahi"
                elif conf >= config.CONFIDENCE_THRESHOLD and margin >= config.MIN_MARGIN:
                    color, text = (0, 255, 0), f"{best_name.replace('_', ' ')}  ({conf * 100:.0f}%)"
                else:
                    color = (0, 0, 255)
                    text = f"Not sure (best guess: {best_name.replace('_', ' ')} {conf * 100:.0f}%)"

        display = frame.copy()
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)
        cv2.rectangle(display, (0, 0), (display.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(display, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

        h, w = display.shape[:2]
        if img is not None:
            preview = cv2.cvtColor(cv2.resize(img, (256, 128), interpolation=cv2.INTER_NEAREST),
                                   cv2.COLOR_GRAY2BGR)
            display[60:188, w - 266:w - 10] = preview
        info = f"paper {stats['paper'] * 100:.0f}%  ink {stats['ink'] * 100:.1f}%  width {stats['width'] * 100:.0f}%"
        cv2.putText(display, info, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Signature Recognition", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
