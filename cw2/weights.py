"""Explicit official-weight download; never downloads any dataset."""
from pathlib import Path
from urllib.request import urlopen

from .data import sha256

WEIGHT_URL = 'https://download.pytorch.org/models/resnet18-f37072fd.pth'
WEIGHT_SHA256 = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'


def ensure_weights(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'resnet18-f37072fd.pth'
    if not path.exists():
        temporary = path.with_suffix('.download')
        with urlopen(WEIGHT_URL, timeout=60) as source, temporary.open('wb') as target:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                target.write(chunk)
        if sha256(temporary) != WEIGHT_SHA256:
            raise ValueError('Official checkpoint SHA256 mismatch')
        temporary.replace(path)
    if sha256(path) != WEIGHT_SHA256:
        raise ValueError('Official checkpoint SHA256 mismatch')
    return path
