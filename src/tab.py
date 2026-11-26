from notes import OPEN_STRINGS

MAX_FRET = 12


def candidates(pitch):
    """Return all (string, fret) positions that play this MIDI pitch."""
    result = []
    for string, open_pitch in OPEN_STRINGS.items():
        fret = pitch - open_pitch
        if 0 <= fret <= MAX_FRET:
            result.append((string, fret))
    return result

def cost(prev, cur):
    """How hard it is to move from prev to cur (lower is easier)."""
    if prev[1] == 0 or cur[1] == 0:   # an open string: the hand doesn't need to move
        move = 0
    else:
        move = abs(prev[1] - cur[1])
    return move + 0.1 * cur[1]
def best_path(pitches, extra=None):
    if extra is None:
        extra = [{} for _ in pitches] 

    steps = []

    first = {}
    for pos in candidates(pitches[0]):
        first[pos] = (0.1 * pos[1] + extra[0].get(pos, 0), None)
    steps.append(first)

    for i, pitch in enumerate(pitches[1:], start=1):
        prev_step = steps[-1]
        step = {}
        for cur in candidates(pitch):
            best_total,  best_prev = None, None
            for prev, (prev_total, _) in prev_step.items():
                total = prev_total + cost(prev, cur) + extra[i].get(cur, 0)
                if best_total is None or total < best_total:
                    best_total, best_prev = total, prev
            step[cur] = (best_total, best_prev)
        steps.append(step)
    last = steps[-1]
    pos = min(last, key=lambda p: last[p][0])
    path = []
    for step in reversed(steps):
        path.append(pos)
        pos = step[pos][1]
    return path[::-1]   



if __name__ == "__main__":
    print(best_path([48, 50, 52, 53]))
    print(best_path([45, 53, 50, 60]))