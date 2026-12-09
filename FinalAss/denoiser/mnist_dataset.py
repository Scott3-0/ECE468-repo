"""Download, verify and load the original MNIST IDX files.

Source: http://yann.lecun.com/exdb/mnist/. That site often refuses
downloads, so byte-identical mirrors of the same four files are tried
next. Every file is checked against its known MD5 sum.
"""

import gzip
import hashlib
import shutil
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MNIST_URLS = (
    "http://yann.lecun.com/exdb/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
)

MNIST_FILES = {
    "train_images": ("train-images-idx3-ubyte.gz",
                     "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz",
                     "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz",
                    "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz",
                    "ec29112dd5afa0611ce80d1b7f02629c"),
}


class IdxFile:
    """Reader for the IDX binary format used by MNIST.

    Header: two zero bytes, a type code (0x08 = unsigned byte) and the
    number of dimensions, then one big-endian uint32 per dimension.
    """

    UBYTE = 0x08

    @classmethod
    def parse(cls, raw):
        """Return the array stored in the IDX bytes ``raw``."""
        if len(raw) < 4 or raw[0] != 0 or raw[1] != 0:
            raise ValueError("not an IDX file (bad magic number)")
        type_code, ndim = raw[2], raw[3]
        if type_code != cls.UBYTE:
            raise ValueError(f"unsupported IDX type code {type_code:#x}")
        header_end = 4 + 4 * ndim
        shape = struct.unpack(f">{ndim}I", raw[4:header_end])
        data = np.frombuffer(raw, dtype=np.uint8, offset=header_end)
        if data.size != int(np.prod(shape)):
            raise ValueError(f"IDX size mismatch: header says {shape}, "
                             f"found {data.size} values")
        return data.reshape(shape)

    @classmethod
    def load(cls, path):
        """Read a plain or gzipped IDX file from ``path``."""
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as handle:
            return cls.parse(handle.read())


class MnistDownloader:
    """Fetch the four MNIST files into ``data_dir`` if they are missing."""

    def __init__(self, data_dir, urls=MNIST_URLS, timeout=30):
        self.data_dir = Path(data_dir)
        self.urls = urls
        self.timeout = timeout

    @staticmethod
    def md5(path):
        digest = hashlib.md5()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def is_valid(self, path, expected_md5):
        return path.is_file() and self.md5(path) == expected_md5

    def fetch(self, name, expected_md5):
        """Return the local path of ``name``, downloading it if needed."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        target = self.data_dir / name
        if self.is_valid(target, expected_md5):
            return target
        errors = []
        for base in self.urls:
            try:
                self._download(base + name, target)
            except OSError as err:
                errors.append(f"{base}: {err}")
                continue
            if self.is_valid(target, expected_md5):
                print(f"downloaded {name} from {base}")
                return target
            errors.append(f"{base}: MD5 mismatch")
        target.unlink(missing_ok=True)
        raise RuntimeError(f"could not download {name}:\n  "
                           + "\n  ".join(errors)
                           + f"\nPlace the file in {self.data_dir} by hand.")

    def _download(self, url, target):
        request = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0 (ECE468 project)"})
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(request, timeout=self.timeout) as resp, \
                open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(target)

    def fetch_all(self):
        """Return ``{key: path}`` for all four MNIST files."""
        return {key: self.fetch(name, md5)
                for key, (name, md5) in MNIST_FILES.items()}


@dataclass
class MnistSplits:
    """Images as float32 in [0, 1] with shape (N, 28, 28, 1)."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


class MnistDataset:
    """Load MNIST and split off a validation set from the training set."""

    def __init__(self, data_dir, validation_fraction=0.1, seed=468):
        self.downloader = MnistDownloader(data_dir)
        self.validation_fraction = validation_fraction
        self.seed = seed

    @staticmethod
    def to_float(images):
        """uint8 (N, 28, 28) -> float32 (N, 28, 28, 1) in [0, 1]."""
        return (images.astype(np.float32) / 255.0)[..., np.newaxis]

    def load(self):
        paths = self.downloader.fetch_all()
        x_train = self.to_float(IdxFile.load(paths["train_images"]))
        y_train = IdxFile.load(paths["train_labels"]).astype(np.int64)
        x_test = self.to_float(IdxFile.load(paths["test_images"]))
        y_test = IdxFile.load(paths["test_labels"]).astype(np.int64)

        order = np.random.default_rng(self.seed).permutation(len(x_train))
        n_val = int(round(self.validation_fraction * len(x_train)))
        val_idx, train_idx = order[:n_val], order[n_val:]
        return MnistSplits(x_train[train_idx], y_train[train_idx],
                           x_train[val_idx], y_train[val_idx],
                           x_test, y_test)
