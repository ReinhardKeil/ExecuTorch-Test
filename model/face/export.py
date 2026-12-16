"""Calibrate on LFW images excluded from verification and package both methods."""

import cv2
import torch
from executorch.backends.arm.ethosu import EthosUCompileSpec
from executorch.backends.arm.quantizer import (
    EthosUQuantizer,
    get_symmetric_quantization_config,
)
from models import (
    DATA,
    ROOT,
    SIDE,
    Detector,
    Embedder,
    align,
    landmarks,
    pairs,
    read,
    tensor,
)
from torch.export.pt2_archive._package import package_pt2
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e


def quantize(model, samples):
    example = (samples[0],)
    graph = torch.export.export(model, example).module(check_guards=False)
    q = EthosUQuantizer(EthosUCompileSpec(target="ethos-u85-256"))
    q.set_global(get_symmetric_quantization_config(is_per_channel=True))
    prepared = prepare_pt2e(graph, q)
    with torch.no_grad():
        for sample in samples:
            prepared(sample)
    return torch.export.export(convert_pt2e(prepared), example)


if __name__ == "__main__":
    detector = Detector().eval()
    held = {p for a, b, _ in pairs() for p in (a, b)}
    paths = sorted(set(DATA.glob("*/*.jpg")) - held)
    import random

    images, faces = [], []
    with torch.no_grad():
        for path in random.Random(37).sample(paths, 64):
            rgb = cv2.resize(read(path), (SIDE, SIDE))
            pts, score = landmarks(detector(tensor(rgb)))
            if score > 0.5:
                faces.append(tensor(align(rgb, pts)))
            images.append(tensor(rgb))
    print("calibration", len(images), len(faces))
    programs = {
        "detect": quantize(detector, images),
        "embed": quantize(Embedder().eval(), faces),
    }
    package_pt2(ROOT / "Faces.pt2", exported_programs=programs)
