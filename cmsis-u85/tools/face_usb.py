"""Face demo SDSIO USB server for AppKit-E8 (Arm SDS 3.1)."""
import argparse
import json
import struct
from contextlib import closing
from pathlib import Path

import usb1

HEADER = struct.Struct("<4I")
BLOCK = struct.Struct("<II")
FACE = struct.Struct("<15fiIf")
SIZE = 256 * 256 * 3
ALIVE, PLAY, START = 0x10000000, 0x20000000, 0x80000000


def blocks(f, size):
    while header := f.read(8):
        stamp, length = BLOCK.unpack(header)
        if length != size:
            raise ValueError(f"Expected {size} bytes, got {length}")
        data = f.read(size)
        if len(data) != size:
            raise ValueError("Truncated SDS block")
        yield stamp, data


def decode(stamp, data):
    count, gallery, saved, focus = HEADER.unpack_from(data)
    if count > 8:
        raise ValueError("Invalid face count")
    faces = []
    for i in range(count):
        v = FACE.unpack_from(data, 16 + i * FACE.size)
        faces.append(dict(box=v[:4], landmarks=v[4:14], confidence=v[14],
                          track=v[15], person=v[16], cosine=v[17]))
    return dict(ms=stamp, gallery=gallery, saved=saved, focus=focus, faces=faces)


def convert(video, dest, fps, limit):
    import cv2
    cap = cv2.VideoCapture(str(video))
    rate = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not rate > 0:
        raise ValueError(f"Cannot decode {video}")
    n = i = 0
    with dest.open("xb") as f:
        while n < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if i >= round(n * rate / min(rate, fps)):
                h, w = frame.shape[:2]
                side = min(h, w)
                x, y = (w - side) // 2, (h - side) // 2
                square = cv2.resize(frame[y:y+side, x:x+side], (256, 256),
                                    interpolation=cv2.INTER_AREA)
                f.write(BLOCK.pack(round(i * 1000 / rate), SIZE))
                f.write(cv2.cvtColor(square, cv2.COLOR_BGR2RGB).tobytes())
                n += 1
            i += 1
    cap.release()
    if not n:
        raise ValueError("No video frames")
    print(f"Prepared {n} input frames", flush=True)


def session(dev, source, output, log, args):
    endpoints = [e.getAddress() for cfg in dev.getDevice() for iface in cfg
                 for setting in iface for e in setting if e.getAttributes() & 3 == 2]
    ep_in, = [e for e in endpoints if e & 128]
    ep_out, = [e for e in endpoints if not e & 128]

    def send(cmd, sid, arg, data=b""):
        msg = HEADER.pack(cmd, sid, arg, len(data)) + data
        if dev.bulkWrite(ep_out, msg, timeout=3000) != len(msg):
            raise IOError("Short USB write")

    def read(n):
        buf = bytearray()
        while len(buf) < n:
            part = dev.bulkRead(ep_in, n - len(buf), timeout=6000)
            if not part:
                raise IOError("Unexpected empty USB transfer")
            buf.extend(part)
        return buf

    mode = PLAY if args.play else 0
    streams = set()
    pending = bytearray()
    count = 0
    requested = False
    send(6, ALIVE | START | mode, (PLAY ^ mode) | 1)
    while True:
        cmd, sid, arg, length = HEADER.unpack(read(16))
        if length > 8192:
            raise ValueError("Invalid SDSIO message")
        data = read(length)
        if cmd == 1:  # OPEN
            name = data.rstrip(b"\0").decode()
            idx = {"FaceInput": 1, "FaceResults": 2}[name]
            if arg != (0 if idx == 1 and args.play else 1):
                raise ValueError("Unexpected stream direction")
            streams.add(idx)
            send(1, idx, arg)
        elif cmd == 2:  # CLOSE
            streams.discard(sid)
            if not streams:
                if pending or not count:
                    raise IOError("Incomplete results")
                return count
        elif cmd == 3:  # WRITE
            if sid == 1 and not args.play:
                remaining = args.frames * (SIZE + BLOCK.size) - source.tell()
                source.write(data[:remaining])
            elif sid == 2:
                remaining = args.frames * 600 - output.tell()
                data = data[:remaining]
                output.write(data)
                pending.extend(data)
                while len(pending) >= 600:
                    stamp, size = BLOCK.unpack_from(pending)
                    if size != 592:
                        raise ValueError("Unexpected result size")
                    row = decode(stamp, pending[8:600])
                    del pending[:600]
                    count += 1
                    print(json.dumps(row), file=log, flush=True)
                    summary = " ".join(f"#{f['track']} P{f['person']} {f['cosine']:.3f}"
                                       for f in row['faces'])
                    print(count, stamp, summary, "SAVED" if row["saved"] else "", flush=True)
                    if count >= args.frames:
                        send(6, 0, ALIVE | START | 1)
                    elif args.enrol and count >= args.enrol and not requested and row["faces"]:
                        send(6, ALIVE | 1, 0)
                        requested = True
                    elif count % 4 == 0:
                        send(6, ALIVE, 0)
            else:
                raise ValueError("Unexpected stream")
        elif cmd == 4 and sid == 1 and args.play:  # READ
            if not 0 < arg <= 8192:
                raise ValueError("Invalid read size")
            remaining = args.frames * (SIZE + BLOCK.size) - source.tell()
            chunk = source.read(min(arg, remaining))
            send(4, sid, int(not chunk), chunk)
        elif cmd == 5:
            send(5, sid, 1)
        elif cmd == 7:  # INFO
            if data:
                raise IOError(f"Board SDS error {data!r}")
        else:
            raise ValueError(f"Unexpected SDSIO command {cmd}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for this session")
    parser.add_argument("--play", type=Path, help="video or FaceInput SDS file")
    parser.add_argument("--fps", type=float, default=5, help="video sampling rate")
    parser.add_argument("--frames", type=int, help="frame limit (default 50 for camera)")
    parser.add_argument("--enrol", type=int, help="request joystick-style save after N playback frames")
    args = parser.parse_args()
    if args.frames is None:
        args.frames = 2**31 if args.play else 50
    if args.frames < 1 or not 0 < args.fps <= 240 or (
            args.enrol is not None and (not args.play or args.enrol < 1)):
        parser.error("Use positive limits and enrol only during playback")
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "FaceInput.0.sds"
    if args.play:
        if args.play.suffix.lower() == ".sds":
            path = args.play
        else:
            convert(args.play, path, args.fps, args.frames)
        with path.open("rb") as f:
            args.frames = min(args.frames, sum(1 for _ in blocks(f, SIZE)))
            if not args.frames:
                raise ValueError("Empty recording")
    with usb1.USBContext() as ctx:
        dev = ctx.openByVendorIDAndProductID(0xc251, 0x8007)
        if not dev:
            raise SystemExit("Connect J2 and reset the AppKit-E8")
        with closing(dev), dev.claimInterface(0), path.open("rb" if args.play else "xb") as source, \
                (args.out / "FaceResults.0.sds").open("xb") as output, \
                (args.out / "results.jsonl").open("x") as log:
            count = session(dev, source, output, log, args)
    with path.open("rb") as f, (args.out / "FaceResults.0.sds").open("rb") as result:
        inputs = blocks(f, SIZE)
        index = 0
        for index, (stamp, _) in enumerate(blocks(result, 592), 1):
            if next(inputs, (None,))[0] != stamp:
                raise ValueError("Input and results out of sync")
        if index != count or count != args.frames or (not args.play and f.read(1)):
            raise ValueError("Unpaired frames")
    print(f"Verified {count} paired frames in {args.out}")


if __name__ == "__main__":
    main()
