#!/usr/bin/env python3
"""
Generate a synthetic nanowire SEM dataset with paired images and segmentation masks.

Usage:
    python generate_dataset.py \
        --num_images 500 \
        --output_dir ./synthetic_dataset \
        --image_size 1536 1024 \
        --patch_size 256 \
        --patch_stride 192 \
        --nm_per_pixel 33.7 \
        --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from synthetic_nanowire_generator import NanowireGenerator, NanowireParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic nanowire SEM dataset"
    )
    parser.add_argument(
        "--num_images", type=int, default=500,
        help="Number of full-size images to generate"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./synthetic_dataset",
        help="Output directory"
    )
    parser.add_argument(
        "--image_size", type=int, nargs=2, default=[1536, 1024],
        metavar=("WIDTH", "HEIGHT"),
        help="Image dimensions in pixels"
    )
    parser.add_argument(
        "--patch_size", type=int, default=256,
        help="Size of square patches"
    )
    parser.add_argument(
        "--patch_stride", type=int, default=192,
        help="Stride between patches"
    )
    parser.add_argument(
        "--nm_per_pixel", type=float, default=33.7,
        help="Scale in nm/pixel (33.7 for 8000×, 26.9 for 10000×)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--no_patches", action="store_true",
        help="Skip patch extraction"
    )
    parser.add_argument(
        "--min_patch_coverage", type=float, default=0.10,
        help="Minimum mask coverage fraction to keep a patch"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Setup output directories
    output_dir = Path(args.output_dir)
    full_dir = output_dir / "full_images"
    full_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_patches:
        patch_img_dir = output_dir / "patches" / "images"
        patch_mask_dir = output_dir / "patches" / "masks"
        patch_img_dir.mkdir(parents=True, exist_ok=True)
        patch_mask_dir.mkdir(parents=True, exist_ok=True)

    # Configure generator
    params = NanowireParams(
        image_width=args.image_size[0],
        image_height=args.image_size[1],
        nm_per_pixel=args.nm_per_pixel,
    )

    gen = NanowireGenerator(params=params, seed=args.seed)

    # Generation loop
    all_metadata = {
        "params": {
            "num_images": args.num_images,
            "image_size": args.image_size,
            "patch_size": args.patch_size,
            "patch_stride": args.patch_stride,
            "nm_per_pixel": args.nm_per_pixel,
            "seed": args.seed,
        },
        "images": [],
    }

    total_patches = 0
    patch_idx = 0
    t_start = time.time()

    for i in range(args.num_images):
        t0 = time.time()
        image, mask, meta = gen.generate()
        t_gen = time.time() - t0

        # Save full images
        Image.fromarray(image).save(full_dir / f"image_{i:04d}.png")
        Image.fromarray(mask).save(full_dir / f"mask_{i:04d}.png")

        # Extract patches
        n_patches = 0
        if not args.no_patches:
            patches = gen.generate_patches(
                image, mask,
                patch_size=args.patch_size,
                stride=args.patch_stride,
                min_coverage=args.min_patch_coverage,
            )
            for img_patch, mask_patch in patches:
                Image.fromarray(img_patch).save(
                    patch_img_dir / f"patch_{patch_idx:06d}.png"
                )
                Image.fromarray(mask_patch).save(
                    patch_mask_dir / f"patch_{patch_idx:06d}.png"
                )
                patch_idx += 1
            n_patches = len(patches)
            total_patches += n_patches

        # Store per-image metadata (without per-wire details to keep JSON small)
        img_meta = {
            "index": i,
            "num_wires": meta["num_wires"],
            "coverage_fraction": meta["coverage_fraction"],
            "image_mean": meta["image_mean"],
            "image_std": meta["image_std"],
            "num_patches": n_patches,
            "generation_time_s": t_gen,
        }
        all_metadata["images"].append(img_meta)

        # Progress
        elapsed = time.time() - t_start
        rate = (i + 1) / elapsed
        eta = (args.num_images - i - 1) / rate if rate > 0 else 0
        print(
            f"[{i+1:4d}/{args.num_images}] "
            f"{meta['num_wires']:4d} wires, "
            f"coverage={meta['coverage_fraction']:.1%}, "
            f"{n_patches:3d} patches, "
            f"{t_gen:.2f}s/img, "
            f"ETA {eta:.0f}s"
        )

    # Summary stats
    coverages = [m["coverage_fraction"] for m in all_metadata["images"]]
    wire_counts = [m["num_wires"] for m in all_metadata["images"]]
    all_metadata["summary"] = {
        "total_images": args.num_images,
        "total_patches": total_patches,
        "mean_coverage": float(np.mean(coverages)),
        "std_coverage": float(np.std(coverages)),
        "mean_wire_count": float(np.mean(wire_counts)),
        "total_time_s": time.time() - t_start,
    }

    # Save metadata
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(all_metadata, f, indent=2)

    print(f"\nDone! Generated {args.num_images} images "
          f"({total_patches} patches) in {time.time() - t_start:.1f}s")
    print(f"Mean coverage: {np.mean(coverages):.1%} ± {np.std(coverages):.1%}")
    print(f"Mean wire count: {np.mean(wire_counts):.0f}")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
