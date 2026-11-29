import cv2
from notes import detect_notes, clean_notes
from tab import candidates, best_path
from fretboard import load_homography, pixel_to_position
from hands import make_detector, fingertips, neck_box
import pandas as pd
from labels import load_positions
from evaluate_tab import position_accuracy


def frame_at(cap, t):
    """Return the video frame at time t (seconds), or None."""
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    return frame if ok else None

def finger_positions(detector, frame, M):
    """All (string, fret) positions that have a fingertip on them."""
    positions = on_neck(fingertips(detector, frame), M)
    if not positions:                               # fretting hand not found: look closer at the neck
        positions = on_neck(fingertips(detector, frame, neck_box(M, frame.shape)), M)
    return positions


def on_neck(hands, M):
    """Fingertip positions that land on the fretboard."""
    positions = []
    for hand in hands:
        for px, py in hand.values():
            pos = pixel_to_position(px, py, M)
            if pos is not None:                     # strumming hand gives None, so it's skipped
                positions.append(pos)
    return positions


def video_choice(cands, fingers, max_dist=2):
    """The audio candidate closest to a fingertip (at most 1 step away), or None."""
    best, best_dist = None, max_dist + 1
    for s, f in cands:
        if f == 0:
            continue                          # open string: no finger to see
        for fs, ff in fingers:
            d = abs(fs - s) + abs(ff - f)     # steps apart: strings + frets
            if d < best_dist:
                best, best_dist = (s, f), d
    return best


def video_tab(clip_id, session):
    """Tab using audio for pitch and video for position (Viterbi as fallback)."""
    notes = clean_notes(detect_notes(f"data/audio/{clip_id}.wav"))
    notes = [n for n in notes if candidates(n["pitch"])]   # drop notes no fret 0-12 can play
    fallback = best_path([n["pitch"] for n in notes])
    detector, M = make_detector(), load_homography(clip_id)
    cap = cv2.VideoCapture(f"data/raw/{clip_id}.mp4")
    tab = []
    for note, fb in zip(notes, fallback):
        fingers = []
        for dt in (0.0, 0.1, 0.2):
            frame = frame_at(cap, note["start"] + dt)
            if frame is not None:
                fingers += finger_positions(detector, frame, M)
        tab.append(video_choice(candidates(note["pitch"]), fingers) or fb)
    return tab, fallback


if __name__ == "__main__":
    clips = pd.read_csv("data/clips.csv")
    clips = clips[clips["session"].isin(["s01", "s02", 's03', "s04"])]
    rows = []
    for clip_id, session in zip(clips["clip_id"], clips["session"]):
        expected = load_positions(f"data/labels/{clip_id}.csv")
        tab, fallback = video_tab(clip_id, session)
        rows.append({"clip": clip_id, "session": session, "expected": len(expected),
                     "audio": position_accuracy(expected, fallback),
                     "video": position_accuracy(expected, tab)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(df.groupby("session")[["expected", "audio", "video"]].sum())