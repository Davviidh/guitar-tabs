import cv2
import gradio as gr
from fusion import frame_at
from pipeline import transcribe, ascii_tab

ORDER = ["nut, low E (thick string)", "nut, high E", "12th fret, low E", "12th fret, high E"]


def show_frame(video, t):
    """Grab the frame at t seconds for clicking corners; resets the clicks."""
    frame = frame_at(cv2.VideoCapture(video), t)
    if frame is None:
        raise gr.Error("Could not read a frame at that time.")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return rgb, rgb, [], f"Click corner 1: **{ORDER[0]}**"


def add_point(base, points, evt: gr.SelectData):
    """Store one clicked corner and draw all corners so far."""
    if base is None:
        raise gr.Error("Press 'Show frame' first.")
    if len(points) < 4:
        points = points + [list(evt.index)]
    img = base.copy()
    for x, y in points:
        cv2.circle(img, (int(x), int(y)), 8, (0, 255, 0), -1)
    if len(points) < 4:
        msg = f"Click corner {len(points) + 1}: **{ORDER[len(points)]}**"
    else:
        msg = "All 4 corners set. Press **Transcribe**."
    return img, points, msg


def run(video, points):
    if video is None or len(points) != 4:
        raise gr.Error("Upload a video and click all 4 corners first.")
    rows = transcribe(video, points)
    table = [[round(t, 2), s, f] for t, s, f in rows]
    return ascii_tab(rows), table


with gr.Blocks(title="Guitar tabs from video") as demo:
    gr.Markdown("# Guitar tabs from video\n"
                "Upload a clip (still camera, single notes, neck from nut to 12th fret visible), "
                "pick a frame where your fretting hand is off the neck, click the 4 corners, then transcribe.")
    base = gr.State(None)
    points = gr.State([])
    with gr.Row():
        video = gr.File(label="Guitar video", file_types=["video"], type="filepath")
        with gr.Column():
            t = gr.Number(value=3, label="Calibration frame (seconds)")
            frame_btn = gr.Button("Show frame")
            status = gr.Markdown()
    image = gr.Image(label="Click the 4 fretboard corners", interactive=False)
    go = gr.Button("Transcribe", variant="primary")
    tab_out = gr.Code(label="Tab")
    table = gr.Dataframe(headers=["time (s)", "string", "fret"], label="Notes")

    frame_btn.click(show_frame, [video, t], [image, base, points, status])
    image.select(add_point, [base, points], [image, points, status])
    go.click(run, [video, points], [tab_out, table])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()