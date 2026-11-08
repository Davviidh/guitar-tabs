import sys
import cv2

cap = cv2.VideoCapture(sys.argv[1])
start = float(sys.argv[2]) if len(sys.argv) > 2 else 0
cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
fps = cap.get(cv2.CAP_PROP_FPS)
playing = False
ok, frame = cap.read()
while ok:
    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    show = cv2.resize(frame, None, fx=0.5, fy=0.5)
    cv2.putText(show, f"{t:.2f}s", (10, 30), 0, 1, (0, 0, 255), 2)
    cv2.imshow("video", show)
    key = cv2.waitKey(int(1000 / fps) if playing else 0) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" "):
        playing = not playing                     # space: play / pause
    if key == ord("m"):
        print(f"{t:.2f}")                         # m: print this time
    if key == ord("a"):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t - 1) * 1000)
        start = float(sys.argv[2]) if len(sys.argv) > 2 else 0   
    if playing or key in (ord("d"), ord("a")):
        ok, frame = cap.read()                    # d: next frame (when paused)