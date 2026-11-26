import cv2
import pandas as pd
from notes import detect_notes, clean_notes
from tab import candidates, best_path
from fretboard import load_homography
from hands import make_detector
from fusion import frame_at, finger_positions, video_choice
from labels import load_positions
from evaluate_tab import position_accuracy

ALL_DTS = (0.0, 0.1, 0.2, 0.3, 0.4)
FRAME_SETS = {"+0": (0.0,), "+0..0.2": (0.0, 0.1, 0.2), "+0..0.4": ALL_DTS}


def finger_data(clip_id, detector):
    """Pitches of the detected notes, and the fingertip positions at each frame time."""
    notes = clean_notes(detect_notes(f"data/audio/{clip_id}.wav"))
    notes = [n for n in notes if candidates(n["pitch"])]
    M = load_homography(clip_id)
    cap = cv2.VideoCapture(f"data/raw/{clip_id}.mp4")
    per_note = []
    for n in notes:
        fingers_at = {}
        for dt in ALL_DTS:
            frame = frame_at(cap, n["start"] + dt)
            fingers_at[dt] = finger_positions(detector, frame, M) if frame is not None else []
        per_note.append(fingers_at)
    return [n["pitch"] for n in notes], per_note


if __name__ == "__main__":
    detector = make_detector()
    clips = pd.read_csv("data/clips.csv")
    clip_ids = clips[clips["session"] == "s03"]["clip_id"]
    data = {c: finger_data(c, detector) for c in clip_ids}      # MediaPipe runs once
    for name, dts in FRAME_SETS.items():
        for max_dist in (0, 1, 2):
            total = 0
            for clip_id, (pitches, per_note) in data.items():
                fallback = best_path(pitches)
                tab = []
                for pitch, fingers_at, fb in zip(pitches, per_note, fallback):
                    fingers = [pos for dt in dts for pos in fingers_at[dt]]
                    tab.append(video_choice(candidates(pitch), fingers, max_dist) or fb)
                expected = load_positions(f"data/labels/{clip_id}.csv")
                total += position_accuracy(expected, tab)
            print(f"frames {name:8} max_dist {max_dist}: {total}/124")