#!/usr/bin/env python3
"""Render the nine deterministic AVReID variants for one query crop."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


CANVAS = (256, 768)
R_SCALES = (0.7, 0.4, 0.2)
I_EVS = (-0.5, -1.0, -1.5)
O_AREAS = (0.10, 0.25, 0.40)


def to_canvas(rgb):
    return Image.fromarray(rgb).resize(CANVAS, Image.Resampling.LANCZOS)


def resolution(rgb, scale):
    height, width = rgb.shape[:2]
    reduced_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    reduced = cv2.resize(rgb, reduced_size, interpolation=cv2.INTER_AREA)
    return cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LANCZOS4)


def illumination(rgb, ev):
    srgb = rgb.astype(np.float64) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    linear = np.clip(linear * (2.0 ** ev), 0.0, 1.0)
    exposed = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.clip(np.rint(exposed * 255.0), 0, 255).astype(np.uint8)


def occlusion(clean, area):
    width, height = clean.size
    box_w = round(width * 0.8)
    box_h = round(area * width * height / box_w)
    left = round(0.5 * width - box_w / 2)
    top = round(0.65 * height - box_h / 2)
    result = clean.copy()
    result.paste((128, 128, 128), (left, top, left + box_w, top + box_h))
    return result


def variants(native):
    clean = to_canvas(native)
    for n, scale in enumerate(R_SCALES, 1):
        yield f"R{n}", to_canvas(resolution(native, scale))
    for n, ev in enumerate(I_EVS, 1):
        yield f"I{n}", to_canvas(illumination(native, ev))
    for n, area in enumerate(O_AREAS, 1):
        yield f"O{n}", occlusion(clean, area)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory")
    args = parser.parse_args()
    with Image.open(args.image) as source:
        native = np.array(ImageOps.exif_transpose(source).convert("RGB"))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for condition, image in variants(native):
        image.save(args.output_dir / f"{condition}.png", compress_level=6)


if __name__ == "__main__":
    main()
