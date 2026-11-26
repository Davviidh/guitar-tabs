import math
import cv2
import torch
import pandas as pd
from PIL import Image
from notes import detect_notes, clean_notes
from tab import candidates, best_path
from fretboard import load_homography
from fusion import frame_at
from dataset import flatten, OFFSETS
from train import make_model, BASIC
from labels import load_positions
from evaluate_tab import position_accuracy
                      
OPEN_COST = -math.log(1 / 12)   
OPEN_COST = 5.0        # chosen on s03 (2.5 picked opens too often); re-check on s04 with open strings
WEIGHT = 30.0          # chosen on s03 (plateau 10-100)    # fret 0: the CNN has no opinion, so the cost of a pure guess


def load_cnn(path="models/fret_cnn.pt"):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = make_model()
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval(), device


def note_probs(model, device, cap, M, start):
    """The CNN's 12 fret probabilities for one note, averaged over its frames."""
    images = []
    for dt in OFFSETS:
        frame = frame_at(cap, start + dt)
        if frame is not None:
            rgb = cv2.cvtColor(flatten(frame, M), cv2.COLOR_BGR2RGB)
            images.append(BASIC(Image.fromarray(rgb)))
    with torch.no_grad():
        probs = torch.softmax(model(torch.stack(images).to(device)), dim=1)
    return probs.mean(dim=0).cpu()


def cnn_tab(clip_id, model, device):
    notes = clean_notes(detect_notes(f"data/audio/{clip_id}.wav"))
    notes = [n for n in notes if candidates(n["pitch"])]
    M = load_homography(clip_id)
    cap = cv2.VideoCapture(f"data/raw/{clip_id}.mp4")
    extra = []
    for n in notes:
        p = note_probs(model, device, cap, M, n["start"])
        costs = {}
        for s, f in candidates(n["pitch"]):
            cnn_cost = OPEN_COST if f == 0 else -math.log(p[f - 1].item() + 1e-6)
            costs[(s, f)] = WEIGHT * cnn_cost
        extra.append(costs)
    pitches = [n["pitch"] for n in notes]
    return best_path(pitches, extra), best_path(pitches)


def cnn_costs(clip_id, model, device):
    """Pitches of the detected notes, and the CNN cost of each candidate position."""
    notes = clean_notes(detect_notes(f"data/audio/{clip_id}.wav"))
    notes = [n for n in notes if candidates(n["pitch"])]
    M = load_homography(clip_id)
    cap = cv2.VideoCapture(f"data/raw/{clip_id}.mp4")
    raw = []
    for n in notes:
        p = note_probs(model, device, cap, M, n["start"])
        raw.append({(s, f): OPEN_COST if f == 0 else -math.log(p[f - 1].item() + 1e-6)
                    for s, f in candidates(n["pitch"])})
    return [n["pitch"] for n in notes], raw


if __name__ == "__main__":
    model, device = load_cnn()
    clips = pd.read_csv("data/clips.csv")
    clip_ids = clips[clips["session"] == "s03"]["clip_id"]
    data = {c: cnn_costs(c, model, device) for c in clip_ids}     # run the CNN once per clip
    for open_cost in (2.5, 5, 10):
        for w in (10, 30, 100):
            total = 0
            for clip_id, (pitches, raw) in data.items():
                extra = [{pos: w * (open_cost if pos[1] == 0 else c) for pos, c in r.items()}
                         for r in raw]
                expected = load_positions(f"data/labels/{clip_id}.csv")
                total += position_accuracy(expected, best_path(pitches, extra))
            print(f"open_cost {open_cost:>4}  weight {w:>3}: {total}/124")
        print(f"weight {w:>3}: {total}/124")