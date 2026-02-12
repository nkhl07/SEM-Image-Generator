#!/usr/bin/env python3
"""
Validate the synthetic nanowire generator against real SEM reference images.

Produces:
    - validation_comparison.png: side-by-side real vs synthetic full images
    - intensity_histograms.png: overlaid intensity histograms
    - patch_comparison.png: 256×256 patch comparisons
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from synthetic_nanowire_generator import NanowireGenerator, NanowireParams

REF_DIR = Path("./refrence_images")
METADATA_BAR_START = 1024


def load_reference_images(n: int = 3) -> list[np.ndarray]:
    """Load and crop reference SEM images."""
    tif_files = sorted(REF_DIR.glob("*.tif"))
    if len(tif_files) < n:
        raise FileNotFoundError(
            f"Need at least {n} reference images in {REF_DIR}, found {len(tif_files)}"
        )
    imgs = []
    for f in tif_files[:n]:
        img = np.array(Image.open(f))[:METADATA_BAR_START, :]
        imgs.append(img)
        print(f"  Loaded {f.name}: {img.shape}, mean={img.mean():.1f}, std={img.std():.1f}")
    return imgs


def generate_synthetic_images(n: int = 3) -> list[tuple[np.ndarray, np.ndarray, dict]]:
    """Generate synthetic images with different seeds."""
    results = []
    for i in range(n):
        gen = NanowireGenerator(seed=100 + i)
        img, mask, meta = gen.generate()
        results.append((img, mask, meta))
        print(f"  Synthetic {i}: {meta['num_wires']} wires, "
              f"coverage={meta['coverage_fraction']:.1%}, "
              f"mean={meta['image_mean']:.1f}, std={meta['image_std']:.1f}")
    return results


def make_comparison_figure(
    real_imgs: list[np.ndarray],
    synth_results: list[tuple[np.ndarray, np.ndarray, dict]],
) -> None:
    """Create side-by-side comparison of real vs synthetic images."""
    n = len(real_imgs)
    fig, axes = plt.subplots(n, 3, figsize=(18, 6 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        real = real_imgs[i]
        synth, mask, meta = synth_results[i]

        axes[i, 0].imshow(real, cmap='gray', vmin=0, vmax=255)
        axes[i, 0].set_title(
            f"Real SEM (mean={real.mean():.0f}, std={real.std():.0f})",
            fontsize=11,
        )
        axes[i, 0].axis('off')

        axes[i, 1].imshow(synth, cmap='gray', vmin=0, vmax=255)
        axes[i, 1].set_title(
            f"Synthetic ({meta['num_wires']} wires, "
            f"mean={meta['image_mean']:.0f}, std={meta['image_std']:.0f})",
            fontsize=11,
        )
        axes[i, 1].axis('off')

        axes[i, 2].imshow(mask, cmap='gray', vmin=0, vmax=255)
        axes[i, 2].set_title(
            f"Mask (coverage={meta['coverage_fraction']:.1%})",
            fontsize=11,
        )
        axes[i, 2].axis('off')

    plt.tight_layout()
    plt.savefig("validation_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved validation_comparison.png")


def make_histogram_figure(
    real_imgs: list[np.ndarray],
    synth_results: list[tuple[np.ndarray, np.ndarray, dict]],
) -> None:
    """Overlay intensity histograms for real and synthetic images."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    # Real histograms
    for i, img in enumerate(real_imgs):
        hist, edges = np.histogram(img.ravel(), bins=256, range=(0, 256), density=True)
        ax.plot(edges[:-1], hist, color='blue', alpha=0.4,
                label='Real' if i == 0 else None, linewidth=0.8)

    # Synthetic histograms
    for i, (img, _, _) in enumerate(synth_results):
        hist, edges = np.histogram(img.ravel(), bins=256, range=(0, 256), density=True)
        ax.plot(edges[:-1], hist, color='red', alpha=0.4,
                label='Synthetic' if i == 0 else None, linewidth=0.8)

    ax.set_xlabel("Pixel Intensity", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Intensity Distribution: Real vs Synthetic SEM Images", fontsize=13)
    ax.legend(fontsize=11)
    ax.set_xlim(0, 260)

    plt.tight_layout()
    plt.savefig("intensity_histograms.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved intensity_histograms.png")


def make_patch_comparison(
    real_imgs: list[np.ndarray],
    synth_results: list[tuple[np.ndarray, np.ndarray, dict]],
    patch_size: int = 256,
    n_patches: int = 4,
) -> None:
    """Compare 256x256 patches side-by-side."""
    fig, axes = plt.subplots(n_patches, 4, figsize=(20, 5 * n_patches))

    # Extract patches from different positions
    rng = np.random.default_rng(0)
    h, w = real_imgs[0].shape

    for i in range(n_patches):
        # Random patch position
        y = rng.integers(0, h - patch_size)
        x = rng.integers(0, w - patch_size)

        # Pick image index (cycle through available)
        img_idx = i % len(real_imgs)

        real_patch = real_imgs[img_idx][y:y+patch_size, x:x+patch_size]
        synth_patch = synth_results[img_idx][0][y:y+patch_size, x:x+patch_size]
        mask_patch = synth_results[img_idx][1][y:y+patch_size, x:x+patch_size]

        # Also show synthetic with mask overlay
        overlay = np.stack([synth_patch]*3, axis=-1)
        mask_rgb = np.zeros_like(overlay)
        mask_rgb[:, :, 1] = (mask_patch > 0).astype(np.uint8) * 80
        overlay = np.clip(overlay.astype(int) + mask_rgb, 0, 255).astype(np.uint8)

        axes[i, 0].imshow(real_patch, cmap='gray', vmin=0, vmax=255)
        axes[i, 0].set_title(f"Real patch (y={y}, x={x})")
        axes[i, 0].axis('off')

        axes[i, 1].imshow(synth_patch, cmap='gray', vmin=0, vmax=255)
        axes[i, 1].set_title("Synthetic patch")
        axes[i, 1].axis('off')

        axes[i, 2].imshow(mask_patch, cmap='gray', vmin=0, vmax=255)
        axes[i, 2].set_title(f"Mask (cov={mask_patch.mean()/255:.0%})")
        axes[i, 2].axis('off')

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title("Synthetic + mask overlay")
        axes[i, 3].axis('off')

    plt.tight_layout()
    plt.savefig("patch_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved patch_comparison.png")


def main() -> None:
    print("Loading reference images...")
    real_imgs = load_reference_images(n=3)

    print("\nGenerating synthetic images...")
    synth_results = generate_synthetic_images(n=3)

    print("\n--- Statistics Comparison ---")
    print(f"{'':30s} {'Real':>15s}  {'Synthetic':>15s}")
    print("-" * 65)

    real_means = [img.mean() for img in real_imgs]
    synth_means = [r[2]["image_mean"] for r in synth_results]
    print(f"{'Mean intensity':30s} {np.mean(real_means):>7.1f} ± {np.std(real_means):>4.1f}  "
          f"{np.mean(synth_means):>7.1f} ± {np.std(synth_means):>4.1f}")

    real_stds = [img.std() for img in real_imgs]
    synth_stds = [r[2]["image_std"] for r in synth_results]
    print(f"{'Std intensity':30s} {np.mean(real_stds):>7.1f} ± {np.std(real_stds):>4.1f}  "
          f"{np.mean(synth_stds):>7.1f} ± {np.std(synth_stds):>4.1f}")

    synth_counts = [r[2]["num_wires"] for r in synth_results]
    print(f"{'Nanowire count':30s} {'N/A':>15s}  "
          f"{np.mean(synth_counts):>7.0f} ± {np.std(synth_counts):>4.0f}")

    synth_cov = [r[2]["coverage_fraction"] for r in synth_results]
    # Estimate real coverage from thresholding
    real_covs = []
    for img in real_imgs:
        # Wire pixels: either dark top (< mode-15) or bright edge (> mode+30)
        mode = np.argmax(np.bincount(img.ravel()))
        wire_mask = (img < mode - 15) | (img > mode + 30)
        real_covs.append(wire_mask.sum() / wire_mask.size)
    print(f"{'Coverage fraction':30s} {np.mean(real_covs):>7.1%} ± {np.std(real_covs):>4.1%}  "
          f"{np.mean(synth_cov):>7.1%} ± {np.std(synth_cov):>4.1%}")

    print("\nGenerating comparison figures...")
    make_comparison_figure(real_imgs, synth_results)
    make_histogram_figure(real_imgs, synth_results)
    make_patch_comparison(real_imgs, synth_results)

    print("\nValidation complete!")


if __name__ == "__main__":
    main()
