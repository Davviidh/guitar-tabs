import json
import os
import cv2
import pandas as pd
from fretboard import load_homography, pixel_to_position
from hands import make_detector, fingertips, neck_box
from fusion import frame_at


CLIP = "vid01"

if __name__ == "__main__":
    df = pd.read_csv("data/dataset/labels.csv")
    df = df[df["clip"] == CLIP]
    notes = df.groupby("note").agg(string=("string", "first"), fret=("fret", "first"),
                                   time=("time", "first")).reset_index()
    detector, M = make_detector(), load_homography(CLIP)
    with open(f"data/calibration/{CLIP}.json") as f:
        corners = json.load(f)["corners"]
    cap = cv2.VideoCapture(f"data/raw/{CLIP}.mp4")
    os.makedirs("data/check", exist_ok=True)
    for row in notes.itertuples():
        frame = frame_at(cap, row.time)
        hands = fingertips(detector, frame) + fingertips(detector, frame, neck_box(M, frame.shape))
        on_neck = []
        for hand in hands:
            for name, (px, py) in hand.items():
                pos = pixel_to_position(px, py, M)
                if pos is not None:
                    on_neck.append((name, pos))
                cv2.circle(frame, (px, py), 8, (0, 0, 255), -1)          # red = fingertip
        for x, y in corners:
            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)               # green = calibration
        cv2.imwrite(f"data/check/{row.note}.jpg", frame)
        print(f"{row.note}  t={row.time:7.2f}  true=({row.string},{row.fret})  "
              f"hands={len(hands)}  on_neck={on_neck}")