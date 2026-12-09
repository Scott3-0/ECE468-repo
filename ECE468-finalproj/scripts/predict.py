"""Super-resolve image files with a saved best checkpoint.

Images are converted to grayscale luminance (Y), as in the dataset builder.
By default each input must already be the LR size of the model (64x64 for
s=4, 32x32 for s=8). With --from-hr, each input is treated as an HR image:
it is center-cropped to 256x256, bicubic-downsampled exactly like
build_bsds500_sr_pairs.py, super-resolved, and scored against the crop.

Example:
    python scripts/predict.py \
        results/s4/best_models/s4_Net2_Net2_B_best.keras \
        photo1.png photo2.jpg --from-hr --out predictions
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401  (adds project root, sets torch backend)
import keras
import numpy as np
from PIL import Image

import sr.layers  # noqa: F401  (registers custom layers)
from sr.metrics import psnr_from_mse
from sr.models import HR_SIZE
from sr.runtime import configure_backend


def load_y(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("YCbCr").getchannel("Y").copy()


def center_crop(image: Image.Image, side: int) -> Image.Image:
    w, h = image.size
    if min(w, h) < side:
        raise ValueError(f"image is {w}x{h}, smaller than {side}x{side}")
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--from-hr", action="store_true",
                        help="inputs are HR images: crop, downsample, score")
    parser.add_argument("--out", type=Path, default=Path("predictions"))
    args = parser.parse_args()

    configure_backend(verbose=False)
    model = keras.models.load_model(args.checkpoint)
    lr_size = model.input_shape[1]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{args.checkpoint.name}: s={HR_SIZE // lr_size}, "
          f"LR input {lr_size}x{lr_size}")

    for path in args.images:
        image = load_y(path)
        hr = None
        if args.from_hr:
            hr_img = center_crop(image, HR_SIZE)
            hr = np.asarray(hr_img, dtype=np.float32) / 255.0
            image = hr_img.resize((lr_size, lr_size),
                                  resample=Image.Resampling.BICUBIC)
        if image.size != (lr_size, lr_size):
            raise ValueError(f"{path}: expected {lr_size}x{lr_size} LR "
                             f"input, got {image.size}. Use --from-hr?")
        lr = np.asarray(image, dtype=np.float32)[None, ..., None] / 255.0
        pred = np.asarray(model.predict(lr, verbose=0))[0, ..., 0]

        tag = args.checkpoint.stem.removesuffix("_best")
        name = f"{path.stem}_{tag}_sr.png"
        display = np.clip(pred, 0.0, 1.0) * 255.0  # clip only for saving
        Image.fromarray(np.round(display).astype(np.uint8)).save(
            args.out / name)
        msg = f"{path.name} -> {args.out / name}"
        if hr is not None:
            psnr = psnr_from_mse(np.mean((pred - hr) ** 2))
            msg += f"  PSNR {float(psnr):.3f} dB (raw output)"
        print(msg)


if __name__ == "__main__":
    main()
