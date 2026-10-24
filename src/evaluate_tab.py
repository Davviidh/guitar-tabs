import difflib
import pandas as pd
from notes import detect_notes, clean_notes, OPEN_STRINGS
from labels import load_positions
from tab import best_path


def position_accuracy(expected, predicted):
    """Match notes by pitch, then count matched notes with the right (string, fret)."""
    exp_pitches = [OPEN_STRINGS[s] + f for s, f in expected]
    pred_pitches = [OPEN_STRINGS[s] + f for s, f in predicted]
    sm = difflib.SequenceMatcher(a=exp_pitches, b=pred_pitches, autojunk=False)
    correct = 0
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            if expected[block.a + k] == predicted[block.b + k]:
                correct += 1
    return correct


def main():
    clips = pd.read_csv("data/clips.csv")
    rows = []
    for clip_id in clips["clip_id"]:
        expected = load_positions(f"data/labels/{clip_id}.csv")
        notes = clean_notes(detect_notes(f"data/audio/{clip_id}.wav"))
        predicted = best_path([n["pitch"] for n in notes])
        print(clip_id, "predicted:", predicted)
        rows.append({"clip": clip_id, "expected": len(expected),
                     "correct": position_accuracy(expected, predicted)})

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\nposition accuracy: {df['correct'].sum()}/{df['expected'].sum()}")


if __name__ == "__main__":
    main()