"""Plot measured Corstone-320 results over the exact firmware input."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

base = Path("cmsis-u85")
log = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "face-results.txt"
lines = log.read_text().splitlines()
if "Test_result: PASS" not in lines:
    raise ValueError("Incomplete or failed FVP run")
raw = (base / "src/sample.h").read_text().split("scene[] = {")[1].split("}")[0]
image = np.fromstring(raw.strip().rstrip(","), dtype=np.uint8, sep=",").reshape(
    256, 256, 3
)
colors = ["#55f2cb", "#ffcf55", "#adc5ff"]
fig = plt.figure(figsize=(11, 6.6), facecolor="#102033")
fig.text(
    0.045,
    0.925,
    "Face recognition on Corstone-320",
    size=21,
    color="white",
    weight="bold",
)
fig.text(
    0.045,
    0.875,
    "Ethos-U85-256    /    YOLO26n + MobileFaceNet    /    FVP measurements",
    color="#b4c6da",
    size=11,
)
for frame in range(2):
    ax = fig.add_axes([0.045 + frame * 0.47, 0.075, 0.44, 0.735])
    ax.imshow(np.roll(image, 4 * frame, axis=1), interpolation="bilinear")
    ax.set_axis_off()
    ax.set_title(
        ["Frame 0     Original image", "Frame 1     Shifted 4 pixels right"][frame],
        loc="left",
        color="white",
        size=12,
        pad=10,
    )
    tracks = set()
    for i, line in enumerate(lines):
        if not line.startswith(f"frame {frame} "):
            continue
        fields = line.split()
        track = int(fields[3])
        tracks.add(track)
        x, y, r, b = map(float, fields[5:9])
        color = colors[track - 1]
        ax.add_patch(
            Rectangle((x, y), r - x, b - y, edgecolor=color, fill=False, lw=1.6)
        )
        pts = np.array(lines[i + 1].split()[1:], float).reshape(5, 2)
        ax.scatter(*pts.T, s=16, c=color, edgecolor="#102033", lw=0.6)
        name = " ".join(fields[11:-2])
        ax.text(
            (x + r) / 2,
            y - 3,
            f"#{track}  {name}  {fields[-1]}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#102033",
            weight="bold",
            bbox={"fc": color, "ec": "none", "pad": 2},
        )
    assert tracks == {1, 2, 3}
fig.text(
    0.045,
    0.028,
    "Labels show track ID, enrolled identity and cosine similarity. Dots mark the five detected landmarks.",
    color="#b4c6da",
    size=10,
)
fig.savefig(base / "fvp-results.png", dpi=130)
