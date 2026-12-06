"""
STEP 1 - Signature photos collect karo (webcam se).

Keys:
  1..9, 0  -> person select (1=Isha ... 9=Anju, 0=Dakshita)
  N        -> 'No_Signature' class: jab signature NAHI hai (chehra, haath, khali kagaz, kamra)
              par box green ho raha ho, tab ye select karke photos lo
  SPACE    -> ek photo save
  A        -> auto-capture ON/OFF (har ~0.4 sec mein ek photo)
  Q        -> quit
"""

import os
import time

import cv2

import config
import utils

KEY_TO_INDEX = {ord(str(i)): (i - 1) for i in range(1, 10)}
KEY_TO_INDEX[ord("0")] = 9
KEY_TO_INDEX[ord("n")] = 10   # N = No_Signature (kuch nahi / chehra / haath / kamra)


def count_images(name):
    folder = os.path.join(config.DATASET_DIR, name)
    if not os.path.isdir(folder):
        return 0
    return len([f for f in os.listdir(folder) if f.lower().endswith(".jpg")])


def main():
    for name in config.ALL_CLASSES:
        os.makedirs(os.path.join(config.DATASET_DIR, name), exist_ok=True)

    cap = utils.open_camera()
    current = 0
    auto = False
    last_save = 0.0
    flash_until = 0.0

    print("Camera chalu. Green box mein signature wala page dikhao.")
    print("Number key dabake person select karo, SPACE se photo save, A se auto, Q se quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame nahi mil raha. Band kar rahe hain.")
            break

        x1, y1, x2, y2 = utils.get_roi_box(frame)
        roi = frame[y1:y2, x1:x2]
        img64, ink = utils.extract_signature(roi)

        name = config.ALL_CLASSES[current]
        now = time.time()

        should_save = False
        if auto and img64 is not None and now - last_save > 0.4:
            should_save = True

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in KEY_TO_INDEX:
            current = KEY_TO_INDEX[key]
            name = config.ALL_CLASSES[current]
        elif key == ord("a"):
            auto = not auto
        elif key == 32:  # SPACE
            if img64 is None:
                print("Signature detect nahi hua - box mein dark pen se signature dikhao.")
            else:
                should_save = True

        if should_save:
            filename = f"{name}_{int(now * 1000)}.jpg"
            cv2.imwrite(os.path.join(config.DATASET_DIR, name, filename), roi)
            last_save = now
            flash_until = now + 0.15

        # ---- drawing ----
        display = frame.copy()
        color = (0, 255, 0) if img64 is not None else (0, 165, 255)
        if now < flash_until:
            color = (255, 255, 255)
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)

        cv2.putText(display, f"Person: {name}  ({count_images(name)} photos)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(display, f"Auto: {'ON' if auto else 'OFF'}   SPACE=save  A=auto  Q=quit",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        status = "Signature mil gaya" if img64 is not None else "Signature nahi dikha"
        cv2.putText(display, status, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # small preview of what the model will see (top-right)
        preview = cv2.cvtColor(img64 if img64 is not None else
                               cv2.resize(ink, (config.IMG_W, config.IMG_H)),
                               cv2.COLOR_GRAY2BGR)
        preview = cv2.resize(preview, (256, 128), interpolation=cv2.INTER_NEAREST)
        h, w = display.shape[:2]
        display[10:138, w - 266:w - 10] = preview

        # counts for everyone (left side)
        for i, p in enumerate(config.ALL_CLASSES):
            mark = ">" if i == current else " "
            key_label = "N" if i == 10 else str((i + 1) % 10)
            label = f"{mark}{key_label} {p}: {count_images(p)}"
            cv2.putText(display, label, (10, 100 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0) if i == current else (200, 200, 200), 1)

        cv2.imshow("Collect Signatures", display)

    cap.release()
    cv2.destroyAllWindows()
    print("\nFinal count:")
    for p in config.ALL_CLASSES:
        print(f"  {p}: {count_images(p)} photos")


if __name__ == "__main__":
    main()
