from basic_pitch.inference import predict

# MIDI number of each open string in standard tuning (6 = low E)
OPEN_STRINGS = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_name(m):
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def detect_notes(wav_path, onset_threshold=0.5, frame_threshold=0.3):
    """Run basic-pitch and return notes as a list of dicts, sorted by start time."""
    _, _, events = predict(
        wav_path,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_frequency=75,     # just below low E (82 Hz)
        maximum_frequency=1400,   # above the highest note on most guitars
    )
    notes = [
        {"start": float(s), "end": float(e), "pitch": int(p), "amp": float(a)}
        for s, e, p, a, _ in events
    ]
    return sorted(notes, key=lambda n: n["start"])


def clean_notes(notes, min_amp=0.4, group_window=0.05):
    """Remove weak notes, then keep only the strongest note in each group
    of notes that start within `group_window` seconds of each other."""
    strong = [n for n in notes if n["amp"] >= min_amp]

    cleaned = []
    for n in strong:
        if cleaned and n["start"] - cleaned[-1]["start"] < group_window:
            if n["amp"] > cleaned[-1]["amp"]:
                cleaned[-1] = n
        else:
            cleaned.append(n)
    return cleaned