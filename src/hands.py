import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from fretboard import load_homography, pixel_to_position

FINGERTIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}


def make_detector():
    """Load the MediaPipe hand model (finds up to 2 hands per image)."""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)


def fingertips(detector, frame):
    """Return a list of hands; each hand is {finger: (px, py)} in pixels."""
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)          # OpenCV is BGR, MediaPipe wants RGB
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    hands = []
    for landmarks in result.hand_landmarks:               # one list of 21 points per hand
        hands.append({name: (int(landmarks[i].x * w), int(landmarks[i].y * h))
                      for name, i in FINGERTIPS.items()})
    return hands


if __name__ == "__main__":
    detector = make_detector()
    M = load_homography("s01")
    frame = cv2.imread("data/frames/clip03.png")
    for n, hand in enumerate(fingertips(detector, frame)):
        print(f"hand {n}:")
        for name, (px, py) in hand.items():
            print(f"  {name:6} {(px, py)} → {pixel_to_position(px, py, M)}")