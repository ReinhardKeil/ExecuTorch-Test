"""Plot three recorded detector inputs with their board-reported boxes and IDs."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from face_usb import SIZE, blocks, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("frames", type=int, nargs=3, help="three 1-based frame numbers")
    parser.add_argument("--input", type=Path, help="original FaceInput file for a replay")
    args = parser.parse_args()
    path = args.input or args.session / "FaceInput.0.sds"
    tiles = {}
    font = cv2.FONT_HERSHEY_SIMPLEX
    with path.open("rb") as f, (args.session / "FaceResults.0.sds").open("rb") as g:
        pairs = zip(blocks(f, SIZE), blocks(g, 592))
        for index, ((ms, rgb), (stamp, payload)) in enumerate(pairs, 1):
            if stamp != ms:
                raise ValueError("Mismatched timestamps")
            if index not in args.frames:
                continue
            row = decode(ms, payload)
            tile = np.full((506, 408, 3), (44, 30, 18), dtype=np.uint8)
            bgr = np.frombuffer(rgb, np.uint8).reshape(256, 256, 3)[:, :, ::-1]
            tile[50:434, 12:396] = cv2.resize(bgr, (384, 384))
            gold, white = (80, 203, 255), (245, 245, 245)
            title = f"FRAME {index:02}    {ms / 1000:.3f} s"
            cv2.putText(tile, title, (16, 33), font, .64, white, 1, cv2.LINE_AA)
            for face in row["faces"]:
                focus = face["track"] == row["focus"]
                color = gold if focus else (191, 235, 66)
                x, y, r, b = [round(1.5 * v) for v in face["box"]]
                cv2.rectangle(tile[50:434, 12:396], (x, y), (r, b), color, 2)
                if focus:
                    name = f"PERSON {face['person']}" if face["person"] else "UNKNOWN"
                    if row["saved"]:
                        name += "   SAVED"
                    elif row["gallery"]:
                        name += f"   {face['cosine']:.3f}"
                    cv2.putText(tile, name, (16, 478), font, .78, gold, 2, cv2.LINE_AA)
            tiles[index] = tile
    if not all(i in tiles for i in args.frames):
        parser.error("Frame outside session")
    if not cv2.imwrite(str(args.session / "preview.png"), np.hstack([tiles[i] for i in args.frames])):
        raise IOError("Cannot write preview")


if __name__ == "__main__":
    main()
