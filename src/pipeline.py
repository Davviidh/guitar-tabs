import os
import subprocess
import tempfile
import cv2
from notes import detect_notes, clean_notes
from tab import candidates, best_path
from fretboard import homography_from_corners
from hands import make_detector
from fusion import frame_at, finger_positions, video_choice

DETECTOR = make_detector()      # created once, on the main thread, reused for every request

STRING_NAMES = {1: "e", 2: "B", 3: "G", 4: "D", 5: "A", 6: "E"}


def transcribe(video_path, corners):
    """Video + 4 fretboard corners -> list of (time, string, fret)."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
                        "-ac", "1", "-ar", "22050", wav], check=True)
        notes = clean_notes(detect_notes(wav))
    notes = [n for n in notes if candidates(n["pitch"])]       # playable on frets 0-12
    fallback = best_path([n["pitch"] for n in notes])
    detector, M = DETECTOR, homography_from_corners(corners)
    cap = cv2.VideoCapture(video_path)
    rows = []
    for note, fb in zip(notes, fallback):
        fingers = []
        for dt in (0.0, 0.1, 0.2):
            frame = frame_at(cap, note["start"] + dt)
            if frame is not None:
                fingers += finger_positions(detector, frame, M)
        s, f = video_choice(candidates(note["pitch"]), fingers) or fb
        rows.append((note["start"], s, f))
    cap.release()
    return rows


def ascii_tab(rows, per_line=16):
    """Turn (time, string, fret) rows into a text tab, 16 notes per line."""
    lines = []
    for i in range(0, len(rows), per_line):
        chunk = rows[i:i + per_line]
        for s in range(1, 7):
            cells = [f"{f:-<3}" if st == s else "---" for _, st, f in chunk]
            lines.append(f"{STRING_NAMES[s]}|" + "".join(cells) + "|")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import json
    with open("data/calibration/clip43.json") as f:
        corners = json.load(f)["corners"]
    print(ascii_tab(transcribe("data/raw/clip43.mp4", corners)))