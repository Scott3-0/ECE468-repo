#!/usr/bin/env python3
"""Final Project 2 dataset builder: fixed BSD500 pairs at scales s=4 and s=8.

Generate exactly 9,600 training pairs per scale and 200 validation pairs per scale
from the official BSDS500 images: train (200) + val (100) for training, test
(200) for validation. No BSDS500 source image crosses the train/test boundary.

Each HR image is a 256x256 uint8 Y-channel crop. Training: four corner crops
per source followed by the eight unique combinations of 90-degree rotations
and a horizontal reflection. Validation: one unaugmented center crop per
source. Bicubic antialias downsampling generates 64x64 (s=4) and 32x32 (s=8)
uint8 LR inputs from the corresponding final HR patches.

Requires Python 3.9+, numpy, Pillow, h5py. No network is required if an
extracted source directory or source ZIP/tar archive is supplied.

Usage:
    # From Final_Project_2 (already containing images.zip and this script):
    python build_bsds500_sr_pairs.py

    # Optional exhaustive LR/HR verification (reads every stored image):
    python build_bsds500_sr_pairs.py --verify-all
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

SOURCE_COUNTS = {"train": 200, "val": 100, "test": 200}
SCALES = (4, 8)
HR_SIZE = 256
TRAIN_CROPS_PER_IMAGE = 4
AUGMENTATIONS = tuple((rotation, mirrored)
                      for mirrored in (False, True)
                      for rotation in (0, 1, 2, 3))
TRAIN_PAIRS = (SOURCE_COUNTS["train"] + SOURCE_COUNTS["val"]) * TRAIN_CROPS_PER_IMAGE * len(AUGMENTATIONS)
TEST_PAIRS = SOURCE_COUNTS["test"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _split_from_path(name: str):
    """Accept images/{train,val,test} and data/images/{train,val,test} layouts."""
    p = Path(name.replace("\\", "/"))
    parts = p.parts
    if "__MACOSX" in parts or p.name.startswith("._"):
        return None  # Ignore macOS AppleDouble metadata files.
    for i in range(len(parts) - 2):
        if parts[i] == "images" and parts[i + 1] in SOURCE_COUNTS:
            if i + 3 == len(parts) and p.suffix.lower() in IMAGE_SUFFIXES:
                return parts[i + 1], p.stem
    return None


def _decode_y(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("YCbCr").getchannel("Y").copy()


def load_source_archive(path: Path):
    """Read the local images.zip archive, without extracting it or using the internet."""
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Expected a BSD500 ZIP of images at {path}")
    images = []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            match = _split_from_path(name)
            if match:
                images.append((*match, _decode_y(archive.read(name))))
    return images


def verify_sources(images):
    counts = Counter(split for split, _name, _image in images)
    if dict(counts) != SOURCE_COUNTS:
        raise ValueError(f"BSDS500 must contain {SOURCE_COUNTS} images; found {dict(counts)}")
    identifiers = [(split, name) for split, name, _image in images]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate source image identifiers detected")
    cross_split_ids = [name for _split, name, _image in images]
    if len(cross_split_ids) != len(set(cross_split_ids)):
        raise ValueError("A source basename occurs across multiple original splits")
    for split, name, im in images:
        if min(im.size) < HR_SIZE:
            raise ValueError(f"{split}/{name}: size {im.size} is too small for a {HR_SIZE}x{HR_SIZE} crop")
    print("BSDS500 source image counts verified:", dict(counts))


def crop_locations(image: Image.Image, train: bool):
    w, h = image.size
    if train:
        return [(0, 0), (w - HR_SIZE, 0),
                (0, h - HR_SIZE), (w - HR_SIZE, h - HR_SIZE)]
    return [((w - HR_SIZE) // 2, (h - HR_SIZE) // 2)]


def augment_hr(hr_patch: np.ndarray, rotation: int, mirrored: bool) -> np.ndarray:
    """Exact pixel permutations only; no interpolating HR augmentation."""
    transformed = np.rot90(hr_patch, k=rotation)
    if mirrored:
        transformed = np.fliplr(transformed)
    return np.ascontiguousarray(transformed, dtype=np.uint8)


def bicubic_downsample(hr_patch: np.ndarray, scale: int) -> np.ndarray:
    low_size = HR_SIZE // scale
    return np.asarray(
        Image.fromarray(hr_patch).resize(
            (low_size, low_size), resample=Image.Resampling.BICUBIC
        ), dtype=np.uint8
    )


def _create_uint8_dataset(group, key: str, count: int, side: int):
    # One image per HDF5 chunk: efficient random minibatch access.
    return group.create_dataset(
        key, shape=(count, side, side), dtype="u1",
        chunks=(1, side, side), compression="gzip", compression_opts=4,
        shuffle=True
    )


def write_pairs(path: Path, images, partition: str):
    """Write a streaming HDF5 dataset, avoiding materializing 9600 HR arrays."""
    if partition not in ("train", "test"):
        raise ValueError("partition must be train or test")
    training = partition == "train"
    count = TRAIN_PAIRS if training else TEST_PAIRS
    sources = sorted(
        ((split, sid, image) for split, sid, image in images
         if (split != "test") == training),
        key=lambda row: (row[0], row[1])
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h.attrs["description"] = "Fixed BSDS500 grayscale super-resolution LR/HR pairs"
        h.attrs["original_source"] = "BIDS/BSDS500; train+val -> train; test -> test"
        h.attrs["partition"] = partition
        h.attrs["hr_size"] = HR_SIZE
        h.attrs["scales"] = np.asarray(SCALES, dtype=np.int32)
        h.attrs["layout"] = "N,H,W"
        h.attrs["dtype"] = "uint8 [0,255]; loader converts LR and HR to float32/255"
        h.attrs["color"] = "YCbCr Y (luminance) extracted with Pillow"
        h.attrs["resize"] = "Pillow BICUBIC antialiased resize HR -> LR"
        h.attrs["train_crops"] = "four image corners per source, 256x256"
        h.attrs["train_augmentation"] = "rot90 k=0,1,2,3, each with and without horizontal flip"
        h.attrs["test_crop"] = "one center crop per source, no augmentation"
        h.attrs["order"] = "sorted split/source; corner index; flip false/true; rotation 0,90,180,270"
        g = h.create_group(partition)
        hr = _create_uint8_dataset(g, "hr", count, HR_SIZE)
        lr = {s: _create_uint8_dataset(g, f"lr_s{s}", count, HR_SIZE // s) for s in SCALES}
        source_ids = g.create_dataset("source_id", (count,), dtype=h5py.string_dtype("utf-8", length=100))
        source_splits = g.create_dataset("source_split", (count,), dtype=h5py.string_dtype("ascii", length=8))
        coords = g.create_dataset("crop_xy", (count, 2), dtype="i4")
        corners = g.create_dataset("crop_index", (count,), dtype="u1")
        rotations = g.create_dataset("rotation_degrees", (count,), dtype="u2")
        flips = g.create_dataset("horizontal_flip", (count,), dtype="u1")

        i = 0
        for source_index, (source_split, sid, im) in enumerate(sources):
            for crop_index, (x, y) in enumerate(crop_locations(im, train=training)):
                original = np.asarray(
                    im.crop((x, y, x + HR_SIZE, y + HR_SIZE)), dtype=np.uint8
                )
                transforms = AUGMENTATIONS if training else ((0, False),)
                for rotation, flip_horizontal in transforms:
                    patch = augment_hr(original, rotation, flip_horizontal)
                    hr[i] = patch
                    for scale in SCALES:
                        lr[scale][i] = bicubic_downsample(patch, scale)
                    source_ids[i] = sid
                    source_splits[i] = source_split
                    coords[i] = (x, y)
                    corners[i] = crop_index
                    rotations[i] = rotation * 90
                    flips[i] = int(flip_horizontal)
                    i += 1
            if (source_index + 1) % 50 == 0:
                print(f"  {partition}: processed {source_index+1}/{len(sources)} source images, {i} pairs")
        if i != count:
            raise AssertionError(f"Incorrect number of {partition} examples: {i} != {count}")
    print(f"Wrote {path}: {count:,} pairs at each of s=4 and s=8; {path.stat().st_size / (1024 ** 2):.1f} MiB")
    return count


def verify_hdf5(path: Path, partition: str, full: bool = False):
    count = TRAIN_PAIRS if partition == "train" else TEST_PAIRS
    with h5py.File(path, "r") as h:
        if list(h.keys()) != [partition]:
            raise AssertionError(f"Unexpected groups in {path}: {list(h.keys())}")
        group = h[partition]
        if group["hr"].shape != (count, HR_SIZE, HR_SIZE) or group["hr"].dtype != np.uint8:
            raise AssertionError("Incorrect HR shape or dtype")
        for scale in SCALES:
            lr = group[f"lr_s{scale}"]
            if lr.shape != (count, HR_SIZE // scale, HR_SIZE // scale) or lr.dtype != np.uint8:
                raise AssertionError(f"Incorrect LR s={scale} shape or dtype")
        if partition == "test":
            if np.any(group["rotation_degrees"][:] != 0) or np.any(group["horizontal_flip"][:] != 0):
                raise AssertionError("Validation/test crops must remain unaugmented")
        else:
            # Each set of 8 rows must span all eight transformation variants.
            angles = group["rotation_degrees"][:].reshape(-1, 8)
            mirror = group["horizontal_flip"][:].reshape(-1, 8)
            reference = {(rotation * 90, int(flipped)) for rotation, flipped in AUGMENTATIONS}
            for row in range(len(angles)):
                observed = set(zip((int(v) for v in angles[row]), (int(v) for v in mirror[row])))
                if observed != reference:
                    raise AssertionError(f"Incomplete augmentation at training crop group {row}")
        indices = range(count) if full else sorted({0, 1, 2, 3, 4, 7, 8, 15, count // 3, count // 2, count - 1})
        for i in indices:
            patch = group["hr"][i]
            for scale in SCALES:
                expected = bicubic_downsample(patch, scale)
                if not np.array_equal(group[f"lr_s{scale}"][i], expected):
                    raise AssertionError(f"LR does not match bicubic downsample of HR at {partition}[{i}], s={scale}")
    print(f"Verified {path}: dimensions, dtypes, augmentation, and {'every' if full else 'sampled'} LR/HR pairing")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--archive", type=Path, default=Path("images.zip"),
                        help="Source image ZIP (default: ./images.zip)")
    parser.add_argument("--out-dir", type=Path, default=Path("Data"),
                        help="Generated HDF5 directory (default: ./Data)")
    parser.add_argument("--verify-all", action="store_true",
                        help="Recheck every LR/HR pair (normally sampled verification is used)")
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(
            f"Cannot find {args.archive}. Open a terminal in Final_Project_2, "
            "which should contain images.zip and build_bsds500_sr_pairs.py. "
            "Keep images.zip compressed."
        )
    if not zipfile.is_zipfile(args.archive):
        parser.error(f"Source file is not a valid ZIP archive: {args.archive}")
    print(f"Reading BSD500 originals from {args.archive}")
    images = load_source_archive(args.archive)
    verify_sources(images)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    training_file = args.out_dir / "training_pairs.h5"
    test_file = args.out_dir / "test_pairs.h5"
    write_pairs(training_file, images, "train")
    write_pairs(test_file, images, "test")
    verify_hdf5(training_file, "train", args.verify_all)
    verify_hdf5(test_file, "test", args.verify_all)
    print("Done. Read Data/training_pairs.h5 and Data/test_pairs.h5 in either starter.")
    print("The images.zip source archive can remain compressed and in place.")


if __name__ == "__main__":
    main()
