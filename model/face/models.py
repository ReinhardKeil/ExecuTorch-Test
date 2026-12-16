"""Public face models and common preprocessing. Run from repository root."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from mobilefacenet import MobileFaceNet
from torch import nn

ROOT = Path(__file__).parent
DATA = Path("test-logs/lfw_funneled")
SIDE = 256
TARGET = np.float32(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ]
)
torch.set_num_threads(4)


def checkpoint(name, digest):
    path = ROOT / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected checkpoint: {path}")
    return path


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        from ultralytics.nn.tasks import PoseModel

        path = checkpoint(
            "yolo26n-face.pt",
            "99482974480a0740ad2812b234540b5c35007bfe566b010d7357daee79e2c33d",
        )
        # Only allow the tensor and network classes used by this checkpoint.
        import importlib

        allowed = []
        for symbol in torch.serialization.get_unsafe_globals_in_checkpoint(path):
            module, name = symbol.rsplit(".", 1)
            if (
                not module.startswith(("torch.nn.", "ultralytics.nn."))
                and symbol != "torch.Size"
            ):
                raise ValueError(symbol)
            allowed.append(getattr(importlib.import_module(module), name))
        with torch.serialization.safe_globals(allowed):
            net = (
                torch.load(path, map_location="cpu", weights_only=True)["model"]
                .float()
                .eval()
            )
        assert isinstance(net, PoseModel)
        self.layers = net.model
        head = self.layers[-1]
        assert head.reg_max == head.nc == 1 and list(head.kpt_shape) == [5, 3]
        # Remove visibility logits before quantization to preserve coordinate precision.
        for layer in head.one2one_cv4_kpts:
            for field in ("weight", "bias"):
                v = getattr(layer, field)
                setattr(
                    layer,
                    field,
                    nn.Parameter(v[[i for i in range(15) if i % 3 != 2]].detach()),
                )
            layer.out_channels = 10

    def forward(self, image):
        x = image.permute(0, 3, 1, 2)
        history = []
        for layer in self.layers[:-1]:
            if isinstance(layer.f, list):
                x = [history[j] for j in layer.f]
            elif layer.f != -1:
                x = history[layer.f]
            x = layer(x)
            history.append(x)
        h = self.layers[-1]
        features = [history[j] for j in h.f]

        def flat(head):
            return torch.cat([y.permute(0, 2, 3, 1).flatten(1, 2) for y in head], 1)

        return (
            flat([h.one2one_cv2[i](v) for i, v in enumerate(features)]),
            flat([h.one2one_cv3[i](v).sigmoid() for i, v in enumerate(features)]),
            flat(
                [
                    h.one2one_cv4_kpts[i](h.one2one_cv4[i](v))
                    for i, v in enumerate(features)
                ]
            ),
        )


class Embedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = MobileFaceNet()
        p = checkpoint(
            "mobilefacenet.pt",
            "90a00ba1d8b0b688af3deb731ed53dca582e6106805d1bc3cfdef55f570493f4",
        )
        self.net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))

    def forward(self, image):
        return self.net(image.permute(0, 3, 1, 2))


def read(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def tensor(rgb):
    return torch.from_numpy(rgb).float().unsqueeze(0) / 255


def pairs():
    lines = Path("test-logs/pairs.txt").read_text().splitlines()
    assert lines[0].split() == ["10", "300"] and len(lines) == 6001

    def photo(name, i):
        return DATA / name / f"{name}_{int(i):04}.jpg"

    for line in lines[1:]:
        p = line.split()
        yield photo(*p[:2]), photo(p[-2] if len(p) == 4 else p[0], p[-1]), len(p) == 3


def landmarks(outputs, size=SIDE):
    _, scores, points = outputs
    i = int(scores.argmax())
    for stride in (8, 16, 32):
        n = size // stride
        if i < n * n:
            anchor = np.array([i % n, i // n]) + 0.5
            return (
                points[0, scores.argmax()].numpy().reshape(5, 2) + anchor
            ) * stride, scores.max().item()
        i -= n * n
    raise ValueError("unexpected detector dimensions")


def align(rgb, points):
    # Complex least-squares similarity, destination pixel to source pixel.
    z = points[:, 0] + 1j * points[:, 1]
    t = TARGET[:, 0] + 1j * TARGET[:, 1]
    a = np.vdot(t - t.mean(), z - z.mean()) / np.sum(abs(t - t.mean()) ** 2)
    b = z.mean() - a * t.mean()
    m = np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag]])
    return cv2.warpAffine(
        rgb, m, (112, 112), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )


if __name__ == "__main__":
    with torch.no_grad():
        print(Embedder().eval()(torch.zeros(1, 112, 112, 3)).shape)
        model = Detector().eval()
        img = cv2.resize(read(next(pairs())[0]), (SIDE, SIDE))
        print(landmarks(model(tensor(img))))
