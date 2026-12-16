"""Ten-fold verification, choosing cosine thresholds on nine folds only."""

import sys

import cv2
import numpy as np
import torch
from models import ROOT, SIDE, Detector, Embedder, align, landmarks, pairs, read, tensor


def batched(detect, embed, batch):
    # Lift the exported batch-one reshapes for host throughput only.
    for graph in (detect, embed):
        for node in graph.graph.nodes:
            if node.target in (
                torch.ops.aten.view.default,
                torch.ops.aten.reshape.default,
                torch.ops.aten.expand.default,
                torch.ops.aten._unsafe_view.default,
            ):
                x, shape = node.args
                if node.target != torch.ops.aten.expand.default:
                    node.target = torch.ops.aten.reshape.default
                if shape[0] > 0:
                    node.args = (x, [batch * shape[0], *shape[1:]])
        graph.recompile()
    return detect.forward, embed.forward


@torch.no_grad()
def evaluate(mode):
    if mode == "float":
        detect, embed = Detector().eval(), Embedder().eval()
    else:
        import torchao.quantization.pt2e.quantize_pt2e  # noqa: F401 - register Q/DQ operators
        from torch.export.pt2_archive._package import load_pt2

        programs = load_pt2(ROOT / "Faces.pt2").exported_programs
        detect, embed = [
            programs[k].module(check_guards=False) for k in ("detect", "embed")
        ]
    rows = list(pairs())
    cache = {}
    failed = 0
    paths = sorted({p for a, b, _ in rows for p in (a, b)})
    batch = 8 if mode == "int8" else 1
    if mode == "int8":
        detect, embed = batched(detect, embed, batch)
    for start in range(0, len(paths), batch):
        chunk = paths[start : start + batch]
        images = [cv2.resize(read(p), (SIDE, SIDE)) for p in chunk]
        images.extend([images[-1]] * (batch - len(images)))
        out = detect(torch.cat([tensor(rgb) for rgb in images]))
        faces = []
        for i, rgb in enumerate(images):
            pts, score = landmarks([v[i : i + 1] for v in out])
            failed += int(i < len(chunk) and score < 0.30)
            faces.append(tensor(align(rgb, pts)))
        vectors = torch.nn.functional.normalize(embed(torch.cat(faces))).numpy()
        cache.update(zip(chunk, vectors))
        if start % 400 == 0:
            print(mode, len(cache), failed, flush=True)
    scores = np.array([cache[a] @ cache[b] for a, b, _ in rows]).reshape(10, 600)
    truth = np.array([same for _, _, same in rows]).reshape(10, 600)
    grid = np.arange(-1, 1.001, 0.005)
    correct = ((scores[:, :, None] >= grid) == truth[:, :, None]).sum(1)
    best = (correct.sum(0) - correct).argmax(1)
    acc = correct[np.arange(10), best] / 600
    print(
        mode,
        "images",
        len(cache),
        "low confidence (best retained)",
        failed,
        "thresholds",
        grid[best],
        "folds",
        acc,
        "mean",
        acc.mean(),
        "std",
        acc.std(),
    )


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("float", "int8"):
        sys.exit("usage: evaluate.py float|int8")
    evaluate(sys.argv[1])
