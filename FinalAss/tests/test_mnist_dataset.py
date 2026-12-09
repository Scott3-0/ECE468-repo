"""IDX parsing tests on small synthetic files (no download needed)."""

import gzip
import struct

import numpy as np
import pytest

from denoiser.mnist_dataset import IdxFile, MnistDownloader


def make_idx(array):
    header = struct.pack(">BBBB", 0, 0, 0x08, array.ndim)
    header += struct.pack(f">{array.ndim}I", *array.shape)
    return header + array.astype(np.uint8).tobytes()


def test_parse_images_round_trip():
    images = np.arange(2 * 28 * 28, dtype=np.uint32).reshape(2, 28, 28) % 256
    parsed = IdxFile.parse(make_idx(images))
    assert parsed.shape == (2, 28, 28)
    np.testing.assert_array_equal(parsed, images)


def test_parse_labels():
    labels = np.array([7, 2, 1, 0])
    np.testing.assert_array_equal(IdxFile.parse(make_idx(labels)), labels)


def test_load_gzip(tmp_path):
    labels = np.array([3, 1, 4, 1, 5])
    path = tmp_path / "labels-idx1-ubyte.gz"
    path.write_bytes(gzip.compress(make_idx(labels)))
    np.testing.assert_array_equal(IdxFile.load(path), labels)


@pytest.mark.parametrize("raw", [b"\x01\x00\x08\x01", b"\x00\x00\x0d\x01"])
def test_rejects_bad_header(raw):
    with pytest.raises(ValueError):
        IdxFile.parse(raw + struct.pack(">I", 0))


def test_rejects_truncated_data():
    raw = make_idx(np.zeros((2, 4, 4)))[:-1]
    with pytest.raises(ValueError):
        IdxFile.parse(raw)


def test_md5_check(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"ECE468")
    downloader = MnistDownloader(tmp_path)
    digest = downloader.md5(path)
    assert downloader.is_valid(path, digest)
    assert not downloader.is_valid(path, "0" * 32)
