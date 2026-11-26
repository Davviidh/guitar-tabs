import difflib
import pandas as pd
from notes import detect_notes, clean_notes
from labels import load_label


def compare(expected, detected):
    """Align two pitch sequences and count correct, missed and extra notes."""
    sm = difflib.SequenceMatcher(a=expected, b=detected, autojunk=False)
    correct = missed = extra = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":        # notes that match
            correct += i2 - i1
        elif tag == "delete":     # expected but not detected
            missed += i2 - i1
        elif tag == "insert":     # detected but not expected
            extra += j2 - j1
        elif tag == "replace":    # wrong pitch: counts as one missed + one extra
            missed += i2 - i1
            extra += j2 - j1
    return correct, missed, extra


def main():
    clips = pd.read_csv("data/clips.csv")
    rows = []
    for clip_id in clips["clip_id"]:
        if clip_id.startswith("vid"):
            continue   
        expected = load_label(f"data/labels/{clip_id}.csv")
        raw = detect_notes(f"data/audio/{clip_id}.wav")

        for version, notes in [("raw", raw), ("cleaned", clean_notes(raw))]:
            c, m, e = compare(expected, [n["pitch"] for n in notes])
            rows.append({"clip": clip_id, "version": version,
                         "expected": len(expected),
                         "correct": c, "missed": m, "extra": e})

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    totals = df.groupby("version")[["correct", "missed", "extra"]].sum()
    p = totals["correct"] / (totals["correct"] + totals["extra"])
    r = totals["correct"] / (totals["correct"] + totals["missed"])
    totals["precision"] = p
    totals["recall"] = r
    totals["f1"] = 2 * p * r / (p + r)
    print()
    print(totals.round(2))


if __name__ == "__main__":
    main()