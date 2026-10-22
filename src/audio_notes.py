import sys
from basic_pitch.inference import predict

NAMES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]

def midi_to_name(m):
    return f"{NAMES[m % 12]}{m // 12 - 1}"

_, _, notes = predict(sys.argv[1])
notes = sorted(notes, key=lambda n: n[0])  # sort by start time

for start, end, pitch, amp, _ in notes:
    print(f"{start:6.2f}s  {midi_to_name(pitch):4} (MIDI {pitch})  amp={amp:.2f}")