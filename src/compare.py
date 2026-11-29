import cv2
import pandas as pd
import torch
from torch.utils.data import DataLoader
from notes import OPEN_STRINGS
from tab import candidates
from fretboard import load_homography
from hands import make_detector
from fusion import frame_at, finger_positions, video_choice
from train import FretDataset, BASIC, make_model, train

TRAIN = ["s01", "s02", "s03", 's04']
TEST = ["yt1"]     # later: ["s05"]
SEEDS = range(5)


def fretted_candidates(s, f):
    return [c for c in candidates(OPEN_STRINGS[s] + f) if c[1] >= 1]


def lowest_fret(cands):
    return min(cands, key=lambda c: c[1])


def notes_table(sessions):
    """One row per note: true position, its candidates, the times of its images."""
    df = pd.read_csv("data/dataset/labels.csv")
    df = df[df["session"].isin(sessions)]
    notes = df.groupby("note").agg(clip=("clip", "first"), string=("string", "first"),
                                   fret=("fret", "first"), times=("time", list)).reset_index()
    notes["cands"] = [fretted_candidates(s, f) for s, f in zip(notes.string, notes.fret)]
    return notes[notes["cands"].str.len() >= 2].reset_index(drop=True)


def mediapipe_picks(notes):
    detector, caps, Ms, picks = make_detector(), {}, {}, []
    for row in notes.itertuples():
        if row.clip not in caps:
            caps[row.clip] = cv2.VideoCapture(f"data/raw/{row.clip}.mp4")
            Ms[row.clip] = load_homography(row.clip)
        fingers = []
        for t in row.times:
            frame = frame_at(caps[row.clip], t)
            if frame is not None:
                fingers += finger_positions(detector, frame, Ms[row.clip])
        picks.append(video_choice(row.cands, fingers))      # None = no finger found
    return picks


def cnn_picks(notes, seed):
    train(TRAIN, TEST, seed=seed)                      # trains, saves models/fret_cnn.pt
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = make_model()
    model.load_state_dict(torch.load("models/fret_cnn.pt", map_location=device))
    model.to(device).eval()
    ds = FretDataset(TEST, BASIC)
    probs = []
    with torch.no_grad():
        for xb, _ in DataLoader(ds, batch_size=16):
            probs.append(torch.softmax(model(xb.to(device)), dim=1).cpu())
    probs = torch.cat(probs)
    picks = []
    for row in notes.itertuples():
        mask = torch.from_numpy((ds.df["note"] == row.note).to_numpy())
        p = probs[mask].mean(dim=0)                    # average the note's images
        picks.append(max(row.cands, key=lambda c: p[c[1] - 1].item()))
    return picks


if __name__ == "__main__":
    notes = notes_table(TEST)
    truth = list(zip(notes.string, notes.fret))
    score = lambda picks: [int(p == t) for p, t in zip(picks, truth)]
    notes["lowest"] = score([lowest_fret(c) for c in notes.cands])
    vc = mediapipe_picks(notes)
    notes["found"] = [int(v is not None) for v in vc]
    notes["mediapipe"] = score([v or lowest_fret(c) for v, c in zip(vc, notes.cands)])
    for s in SEEDS:
        cnn = cnn_picks(notes, s)
        notes[f"cnn{s}"] = score(cnn)
        notes[f"combo{s}"] = score([v or p for v, p in zip(vc, cnn)])
    notes.drop(columns=["times", "cands"]).to_csv("data/compare.csv", index=False)
    n = len(notes)
    cnn = [int(notes[f"cnn{s}"].sum()) for s in SEEDS]
    print(f"\n{n} test notes in {TEST} with 2+ fretted positions")
    print(f"lowest fret: {notes.lowest.sum()}/{n}")
    print(f"mediapipe:   {notes.mediapipe.sum()}/{n}")
    print(f"cnn:         {cnn} out of {n}, mean {sum(cnn) / len(cnn):.1f}")
    combo = [int(notes[f"combo{s}"].sum()) for s in SEEDS]
    print(f"finger found: {notes['found'].sum()}/{n}")
    print(f"mediapipe+cnn: {combo} out of {n}, mean {sum(combo) / len(combo):.1f}")