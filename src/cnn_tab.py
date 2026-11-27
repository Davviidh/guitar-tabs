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
from hands import make_detector
from fusion import finger_positions, video_choice
                      
OPEN_COST = -math.log(1 / 12)   
OPEN_COST = 5.0     # chosen on s03 (2.5 picked open strings too often)
WEIGHT = 30.0              # chosen on s03 (plateau 10-100)
OPEN_IF_FINGER = 10.0      # finger on a fretted candidate -> open string unlikely
OPEN_IF_NO_FINGER = 0.0    # no finger on any fretted candidate -> open string is fine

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


def clip_data(clip_id, model, device, detector):
    """Per note: pitch, CNN cost of each fretted candidate, and whether a finger is on one."""
    notes = clean_notes(detect_notes(f"data/audio/{clip_id}.wav"))
    notes = [n for n in notes if candidates(n["pitch"])]
    M = load_homography(clip_id)
    cap = cv2.VideoCapture(f"data/raw/{clip_id}.mp4")
    pitches, raw, has_finger = [], [], []
    for n in notes:
        cands = candidates(n["pitch"])
        p = note_probs(model, device, cap, M, n["start"])
        fingers = []
        for dt in OFFSETS:
            frame = frame_at(cap, n["start"] + dt)
            if frame is not None:
                fingers += finger_positions(detector, frame, M)
        pitches.append(n["pitch"])
        raw.append({(s, f): -math.log(p[f - 1].item() + 1e-6) for s, f in cands if f > 0})
        has_finger.append(video_choice(cands, fingers) is not None)
    return pitches, raw, has_finger


SESSION = "s04"

if __name__ == "__main__":
    model, device = load_cnn()
    detector = make_detector()
    clips = pd.read_csv("data/clips.csv")
    rows = []
    for clip_id in clips[clips["session"] == SESSION]["clip_id"]:
        pitches, raw, has_finger = clip_data(clip_id, model, device, detector)
        extra = []
        for r, pitch, finger in zip(raw, pitches, has_finger):
            e = {pos: WEIGHT * c for pos, c in r.items()}
            for s, f in candidates(pitch):
                if f == 0:
                    e[(s, f)] = WEIGHT * (OPEN_IF_FINGER if finger else OPEN_IF_NO_FINGER)
            extra.append(e)
        expected = load_positions(f"data/labels/{clip_id}.csv")
        rows.append({"clip": clip_id, "expected": len(expected),
                     "audio": position_accuracy(expected, best_path(pitches)),
                     "cnn": position_accuracy(expected, best_path(pitches, extra))})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(df[["expected", "audio", "cnn"]].sum())