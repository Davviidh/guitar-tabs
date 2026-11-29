import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from fretboard import load_homography, pixel_to_position
import numpy as np
from fretboard import WIDTH, HEIGHT

FINGERTIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}


def make_detector():
    """Load the MediaPipe hand model (finds up to 2 hands per image)."""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)


def fingertips(detector, frame, box=None):
    """Return a list of hands; each hand is {finger: (px, py)} in full-frame pixels.
    With box=(x0, y0, x1, y1), look only inside that part of the frame."""
    x0, y0 = 0, 0
    if box is not None:
        x0, y0, x1, y1 = box
        frame = frame[y0:y1, x0:x1]
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    hands = []
    for landmarks in result.hand_landmarks:
        hands.append({name: (int(landmarks[i].x * w) + x0, int(landmarks[i].y * h) + y0)
                      for name, i in FINGERTIPS.items()})
    return hands


def neck_box(M, frame_shape):
    """Pixel box around the fretboard (plus room for the hand), from the homography."""
    flat = np.float32([[[-150, -200]], [[WIDTH + 150, -200]],
                       [[-150, HEIGHT + 200]], [[WIDTH + 150, HEIGHT + 200]]])
    pts = cv2.perspectiveTransform(flat, np.linalg.inv(M))[:, 0]
    h, w = frame_shape[:2]
    x0, y0 = pts.min(axis=0).astype(int)
    x1, y1 = pts.max(axis=0).astype(int)
    return max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)


if __name__ == "__main__":
    detector = make_detector()
    M = load_homography("s01")
    frame = cv2.imread("data/frames/clip03.png")
    for n, hand in enumerate(fingertips(detector, frame)):
        print(f"hand {n}:")
        for name, (px, py) in hand.items():
            print(f"  {name:6} {(px, py)} → {pixel_to_position(px, py, M)}")