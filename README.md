# Guitar tabs from video

Watch a video of someone playing guitar and write the tab: **which string and fret** each note was played on. Audio alone can find the pitch, but most pitches can be played in 2–3 places on the neck. This project uses the video to decide where.

**Pipeline:** basic-pitch (audio → notes) → per-clip homography of the fretboard (4 clicked corners) → MediaPipe fingertips mapped to (string, fret), plus a ResNet18 fret classifier trained on flattened fretboard images → pick the position for each note.

Version 1 scope: single notes, still camera, standard tuning, frets 0–12, neck from nut to 12th fret visible.

Frozen system for the results below: commit `2fe3c8d1`.

## Final results (frozen system, run once on 2026-11-29)

**Frozen system:** basic-pitch + `clean_notes` for pitch, then Viterbi (audio-only) or audio + MediaPipe fingertips (neck-crop fallback, `max_dist=2`). CNN: ResNet18 fret classifier (ImageNet weights, fine-tuned, RandomPerspective augmentation), trained on sessions s01–s04, 5 seeds. Final per-note rule chosen before the test: MediaPipe if it finds a finger near a candidate, otherwise the CNN.

**Test sets (never used for training or tuning):**
- **s05:** 15 clips of my own playing in a new room, new light and a new camera angle (163 notes, 131 with 2+ possible positions).
- **yt2:** one YouTube lesson from a different channel, single camera, 720p, hand-labeled from the on-screen tab (70 notes, 39 with 2+ possible positions).

### 1. Full pipeline: audio → tab (string + fret correct)

| test set | notes | audio only | audio + MediaPipe |
|---|---|---|---|
| s05 (own playing, new setup) | 163 | 83 (51%) | **158 (97%)** |
| yt2 (YouTube, unseen channel) | 70 | 50 (71%) | 51 (73%) |

### 2. Per note, true pitch given (choosing the position only)

| method | s05 (131) | yt2 (39) |
|---|---|---|
| lowest fret (baseline) | 68 (52%) | 37 (95%) |
| CNN alone, mean of 5 seeds | 122.0 (93%) | 29.0 (74%), range 19–38 |
| MediaPipe (+ lowest-fret fallback) | **130 (99%)** | **39 (100%)** |
| MediaPipe + CNN (frozen final rule) | 125.6 (96%) | 37.4 (96%) |
| MediaPipe found a finger | 124 | 32 |

### What this shows

- **Video fixes the position problem.** On my new session, audio alone gets string + fret right for 51% of notes. Adding the MediaPipe fingertips raises that to 97%.
- **The CNN didn't generalize as well as MediaPipe.** On a new session it gets 93%, but on someone else's video it drops to 74% with big seed-to-seed variance: domain shift from training on four sessions of one player. The CNN fallback I chose before the test (it was slightly better on validation) ended up below the simple lowest-fret fallback. I report the frozen rule as the final result and didn't switch after seeing the test.
- **On yt2 the bottleneck is audio, not video.** Given the true pitch, MediaPipe picks 39/39 correctly. But end-to-end, video only adds one note (50 → 51), so the losses come from note detection and alignment: the clip has chords between the labeled single notes, which add extra detected notes. Also, yt2 is an easy position test (lowest fret is already 95%), because the song sits in open position.
- **Limits:** one YouTube video only (vid01 was used for debugging, so it doesn't count). Single notes only, frets 0–12, still camera, standard tuning.

### Development history (not test results)

- MediaPipe initially failed on a split-screen YouTube lesson (vid01): it only detected the picking hand. Fix: search a crop around the calibrated neck when no fingertip lands on the neck. vid01 went from 16/28 to 26/28. Own sessions went from 419 to 422 on s01–s04.
- Validation (s04, low camera angle): audio 85/163 → MediaPipe 157/163; CNN 110.6/128 per note.

## How to run

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir -p models
curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
python src/app.py
```
Needs ffmpeg installed (`brew install ffmpeg`).

![demo](docs/demo.png)
