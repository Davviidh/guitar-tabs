import json
import sys
import cv2

ORDER = ["nut, low E (string 6)", "nut, high E (string 1)",
         "12th fret, low E (string 6)", "12th fret, high E (string 1)"]


def click_corners(image_path):
    """Show the image and return the 4 clicked corners as [(x, y), ...]."""
    img = cv2.imread(image_path)
    points = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            cv2.circle(img, (x, y), 5, (0, 0, 255), -1)   # red dot where you clicked
            cv2.imshow("frame", img)
            if len(points) < 4:
                print("Now click:", ORDER[len(points)])

    cv2.imshow("frame", img)
    cv2.setMouseCallback("frame", on_click)
    print("Click:", ORDER[0])
    while len(points) < 4:
        cv2.waitKey(50)        # keeps the window responsive
    cv2.waitKey(500)           # half a second to see the last dot
    cv2.destroyAllWindows()
    return points


if __name__ == "__main__":
    image_path, session = sys.argv[1], sys.argv[2]
    corners = click_corners(image_path)
    out = f"data/calibration/{session}.json"
    with open(out, "w") as f:
        json.dump({"image": image_path, "corners": corners}, f, indent=2)
    print("Saved", corners, "to", out)