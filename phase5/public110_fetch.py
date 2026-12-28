"""Fetch the original weights with pinned digests. Run in a new working directory."""

import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen


def fetch(url, limit):
    with urlopen(url, timeout=90) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("oversize response")
    return data


def store(name, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("unexpected weight hash")
    with Path(name).open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    asset = "resnet110_cifar100-2280-d8d397a7.pth"
    url = "https://github.com/osmr/imgclsmob/releases/download/v0.0.190/" + asset
    with zipfile.ZipFile(io.BytesIO(fetch(url + ".zip", 8000000))) as z:
        if z.getinfo(asset).file_size > 8000000:
            raise ValueError("oversize zip entry")
        store(
            "img.pth",
            z.read(asset),
            "983c611c3cd4236bb6f7f474855adbf002435feaaa04724c385386b8bd9bb952",
        )
    store(
        "mit.pth",
        fetch(
            "https://shape2prog.csail.mit.edu/repo/resnet110_vanilla/ckpt_epoch_240.pth",
            16000000,
        ),
        "75dc04faf468c078f1dfa010b51069fa3a8a4b91145379574e05c8e63e7441a9",
    )
