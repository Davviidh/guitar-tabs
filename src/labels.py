import pandas as pd
from notes import OPEN_STRINGS

def load_label(path):
   """Read a string,fret CSV and return the expected MIDI pitches in order."""
   try:
         df = pd.read_csv(path)
   except pd.errors.EmptyDataError:
       raise ValueError(f"Label file is empty: {path}")
   return [OPEN_STRINGS[s] + f for s, f in zip(df["string"], df["fret"])]
def load_positions(path):
    """Read a string,fret CSV and return the expected (string, fret) positions in order."""
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError(f"Label file is empty: {path}")
    return [(int(s), int(f)) for s, f in zip(df["string"], df["fret"])]