import os
import difflib
import cv2
import numpy as np
import pandas as pd
from notes import detect_notes, clean_notes, OPEN_STRINGS
from labels import load_positions
from fretboard import load_homography, WIDTH, HEIGHT
from fusion import frame_at

PAD = 40                      # extra pixels above and below the neck, so the whole hand fits
OFFSETS = (0.0, 0.1, 0.2)     # seconds after the note start: 3 images per note
OUT_DIR = "data/dataset"


def flatten(frame, M):
    """Flatten the fretboard like in Step 4, with PAD pixels of margin above and below."""
    shift = np.array([[1, 0, 0], [0, 1, PAD], [0, 0, 1]], dtype=np.float64)
    return cv2.warpPerspective(frame, shift @ M, (WIDTH, HEIGHT + 2 * PAD))


def matched_notes(expected, notes):
    """Pair each label (string, fret) with its detected note, matching by pitch."""
    exp_pitches = [OPEN_STRINGS[s] + f for s, f in expected]
    det_pitches = [n["pitch"] for n in notes]
    sm = difflib.SequenceMatcher(a=exp_pitches, b=det_pitches, autojunk=False)
    pairs = []
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            pairs.append((expected[block.a + k], notes[block.b + k]))
    return pairs


def main():
    os.makedirs(f"{OUT_DIR}/images", exist_ok=True)
    clips = pd.read_csv("data/clips.csv")
    rows = []
    for clip_id, session in zip(clips["clip_id"], clips["session"]):
        labels = pd.read_csv(f"data/labels/{clip_id}.csv")
        if "time" in labels.columns:
            # hand-timed labels (lesson video): times come from the file, no audio
            pairs = [((int(r.string), int(r.fret)), {"start": float(r.time)})
                     for r in labels.itertuples()]
            offsets = (0.0, 0.1)
        else:
            expected = load_positions(f"data/labels/{clip_id}.csv")
            notes = clean_notes(detect_notes(f"data/audio/{clip_id}.wav"), repeat_window=1.5)
            pairs = matched_notes(expected, notes)
            offsets = OFFSETS
        M = load_homography(clip_id)
        cap = cv2.VideoCapture(f"data/raw/{clip_id}.mp4")
        for k, ((string, fret), note) in enumerate(pairs):
            if fret == 0:
                continue
            for j, dt in enumerate(offsets):
                frame = frame_at(cap, note["start"] + dt)
                if frame is None:
                    continue
                name = f"{clip_id}_n{k:02d}_{j}.png"
                cv2.imwrite(f"{OUT_DIR}/images/{name}", flatten(frame, M))
                rows.append({"image": name, "clip": clip_id, "session": session,
                             "note": f"{clip_id}_n{k:02d}", "string": string, "fret": fret, "time": note["start"] + dt})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/labels.csv", index=False)
    print(df.groupby("clip").size())
    print(f"{len(df)} images saved to {OUT_DIR}/images")


if __name__ == "__main__":
    main()