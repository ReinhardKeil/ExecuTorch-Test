"""Fetch the funneled LFW release and View 2 pair list used by scikit-learn."""

import hashlib
import tarfile
import urllib.request
from pathlib import Path

root = Path("test-logs")
root.mkdir(exist_ok=True)
for name, file_id, digest in [
    (
        "lfw.tgz",
        5976015,
        "b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a",
    ),
    (
        "pairs.txt",
        5976006,
        "ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592",
    ),
]:
    path = root / name
    if not path.exists():
        urllib.request.urlretrieve(
            f"https://ndownloader.figshare.com/files/{file_id}", path
        )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")
with tarfile.open(root / "lfw.tgz") as archive:
    for item in archive:
        if (
            item.isfile()
            and item.name.endswith(".jpg")
            and not (root / item.name).exists()
        ):
            archive.extract(item, root, filter="data")
