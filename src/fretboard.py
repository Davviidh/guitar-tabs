import json
import cv2
import numpy as np
import math

WIDTH, HEIGHT = 600, 100   # flat fretboard size: nut (x=0) to 12th fret (x=600)

NUT_INSET = 12
STRING_6, STRING_1 = 0.00, 0.95   # where the outer strings sit (0 = top edge, 1 = bottom edge), measured on s01
def load_homography(session):
    """Return the 3x3 matrix that maps video pixels to the flat fretboard."""  # nut end is narrower: its edges sit 12 px in from the top and bottom

    dst = np.float32([[0, NUT_INSET], [0, HEIGHT - NUT_INSET], [WIDTH, 0], [WIDTH, HEIGHT]])
    with open(f"data/calibration/{session}.json") as f:
        corners = json.load(f)["corners"]
    src = np.float32(corners)

    return cv2.getPerspectiveTransform(src, dst)


def pixel_to_position(px, py, M):
    """Map a video pixel to (string, fret) on the fretboard, or None if off the neck."""
    pt = np.float32([[[px, py]]])
    x, y = cv2.perspectiveTransform(pt, M)[0][0]
    if not (-10 <= x < WIDTH):
        return None
    top = NUT_INSET * (1 - x / WIDTH)                 # taper: edges move in toward the nut
    bottom = HEIGHT - top
    rel = (y - top) / (bottom - top)                  # 0 = top edge, 1 = bottom edge
    if not (-0.25 <= rel <= 1.25):                      # small margin: outer strings sit on the edges
        return None
    t = (rel - STRING_6) / (STRING_1 - STRING_6)      # 0 at string 6, 1 at string 1
    string = min(max(6 - round(t * 5), 1), 6)         # nearest string, kept in 1..6
    fret = max(1, math.ceil(-12 * math.log2(1 - x / (2 * WIDTH))))
    return string, fret

def homography_from_corners(corners):
    """3x3 matrix from the 4 clicked corners (nut low E, nut high E, 12th low E, 12th high E)."""
    dst = np.float32([[0, NUT_INSET], [0, HEIGHT - NUT_INSET], [WIDTH, 0], [WIDTH, HEIGHT]])
    return cv2.getPerspectiveTransform(np.float32(corners), dst)


def load_homography(session):
    """Return the 3x3 matrix that maps video pixels to the flat fretboard."""
    with open(f"data/calibration/{session}.json") as f:
        corners = json.load(f)["corners"]
    return homography_from_corners(corners)

if __name__ == "__main__":
    M = load_homography("s01")

    img = cv2.imread("data/frames/clip03.png")

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print((x, y), "→", pixel_to_position(x, y, M))

    cv2.imshow("frame", img)
    cv2.setMouseCallback("frame", on_click)
    cv2.waitKey(0)
    cv2.destroyAllWindows()