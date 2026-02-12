"""
Synthetic Nanowire SEM Image Generator

Produces paired (synthetic SEM image, ground truth binary segmentation mask) outputs
for training a CycleGAN pipeline for unsupervised nanowire segmentation.

Based on measured statistics from real SEM images acquired on FEI SEM with TLD
in SE mode at 5.00 kV, 50 pA.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class NanowireParams:
    """Physical and rendering parameters for synthetic nanowire generation.

    All length parameters in nm unless otherwise noted.  Pixel-scale values are
    derived at runtime from *nm_per_pixel*.
    """
    # Image dimensions (pixels)
    image_width: int = 1536
    image_height: int = 1024

    # Scale
    nm_per_pixel: float = 33.7  # 8,000× magnification

    # --- Nanowire geometry (nm) ---
    # Calibrated from reference images: wires are ~5-12px wide, ~25-80px long
    width_min: float = 120.0
    width_max: float = 450.0
    width_mean: float = 250.0
    width_std: float = 70.0

    length_min: float = 800.0
    length_max: float = 5000.0
    length_mean: float = 2200.0
    length_std: float = 800.0

    height_min: float = 50.0
    height_max: float = 150.0
    height_mean: float = 90.0
    height_std: float = 25.0

    # --- Orientation ---
    preferred_angles: list[float] = field(default_factory=lambda: [0.0, 60.0, 120.0])
    angle_std: float = 7.0  # Gaussian noise σ in degrees
    random_orientation_fraction: float = 0.10  # fraction with random angle

    # --- Spatial distribution ---
    # Higher counts needed to match ~25-35% coverage in real images
    num_wires_min: int = 700
    num_wires_max: int = 1200
    num_clusters: int = 25  # Poisson mean for cluster centers
    cluster_std_px: float = 160.0  # spatial spread of each cluster (pixels)

    # --- Intensity model (0–255 uint8) ---
    substrate_mean: float = 130.0
    substrate_noise_std: float = 5.0
    substrate_gradient_amplitude: float = 10.0  # low-freq intensity variation

    wire_top_mean: float = 95.0
    wire_top_std: float = 8.0

    edge_brightness_mean: float = 205.0
    edge_brightness_std: float = 15.0
    edge_width_px: float = 1.5

    # Detector-facing edges are brighter
    edge_asymmetry: float = 0.15  # fraction brighter on upper-left edges

    # Side face (visible due to 3D tilt)
    side_face_intensity: float = 90.0

    # 3D projection offset (pixels) — depends on height
    tilt_angle_deg: float = 8.0  # effective viewing tilt — increased for visible side faces

    # --- Debris ---
    num_debris_min: int = 20
    num_debris_max: int = 50
    debris_brightness_mean: float = 190.0
    debris_size_max_px: int = 3

    # --- Final noise ---
    final_noise_std: float = 5.0


class NanowireGenerator:
    """Generates synthetic SEM images of nanowires with paired segmentation masks."""

    def __init__(self, params: Optional[NanowireParams] = None, seed: int = 42):
        self.params = params or NanowireParams()
        self.rng = np.random.default_rng(np.random.SeedSequence(seed))

    def _nm_to_px(self, nm: float) -> float:
        return nm / self.params.nm_per_pixel

    def _sample_wire_geometry(self) -> dict:
        """Sample a single nanowire's geometric properties."""
        p = self.params

        width_nm = np.clip(
            self.rng.normal(p.width_mean, p.width_std),
            p.width_min, p.width_max
        )
        length_nm = np.clip(
            self.rng.normal(p.length_mean, p.length_std),
            p.length_min, p.length_max
        )
        height_nm = np.clip(
            self.rng.normal(p.height_mean, p.height_std),
            p.height_min, p.height_max
        )

        # Enforce minimum aspect ratio
        if length_nm / width_nm < 3.0:
            length_nm = width_nm * self.rng.uniform(4.0, 8.0)

        # Orientation
        if self.rng.random() < p.random_orientation_fraction:
            angle = self.rng.uniform(0, 180)
        else:
            base = self.rng.choice(p.preferred_angles)
            angle = base + self.rng.normal(0, p.angle_std)

        return {
            "width_px": self._nm_to_px(width_nm),
            "length_px": self._nm_to_px(length_nm),
            "height_px": self._nm_to_px(height_nm),
            "angle_deg": angle % 180,
        }

    def _sample_positions(self, n_wires: int) -> np.ndarray:
        """Sample clustered nanowire center positions."""
        p = self.params
        n_clusters = self.rng.poisson(p.num_clusters)
        n_clusters = max(n_clusters, 3)

        # Cluster centers (uniformly in image with some margin)
        margin = 50
        cluster_cx = self.rng.uniform(margin, p.image_width - margin, n_clusters)
        cluster_cy = self.rng.uniform(margin, p.image_height - margin, n_clusters)

        # Assign wires to clusters
        assignments = self.rng.integers(0, n_clusters, n_wires)

        positions = np.zeros((n_wires, 2))
        for i in range(n_wires):
            ci = assignments[i]
            positions[i, 0] = cluster_cx[ci] + self.rng.normal(0, p.cluster_std_px)
            positions[i, 1] = cluster_cy[ci] + self.rng.normal(0, p.cluster_std_px)

        return positions

    def _compute_wire_polygons(self, cx: float, cy: float, geom: dict) -> dict:
        """Compute the polygon vertices for a nanowire's top face, side face, and footprint.

        Returns dict with keys: 'top', 'bottom', 'side_left', 'side_right',
        'edge_lines_top', 'edge_lines_bottom'.
        """
        p = self.params
        w = geom["width_px"] / 2
        l = geom["length_px"] / 2
        h = geom["height_px"]
        angle = math.radians(geom["angle_deg"])

        # 3D offset for top face (tilt effect)
        tilt = math.radians(p.tilt_angle_deg)
        # Offset direction: upper-left (simulating detector position)
        dx_tilt = -h * math.sin(tilt) * 0.7
        dy_tilt = -h * math.sin(tilt) * 0.7

        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        # Bottom face corners (footprint on substrate)
        corners_bottom = np.array([
            [-l, -w],
            [l, -w],
            [l, w],
            [-l, w],
        ], dtype=np.float64)

        # Rotate
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        corners_bottom = corners_bottom @ rot.T
        corners_bottom[:, 0] += cx
        corners_bottom[:, 1] += cy

        # Top face = bottom face shifted by tilt offset
        corners_top = corners_bottom.copy()
        corners_top[:, 0] += dx_tilt
        corners_top[:, 1] += dy_tilt

        # Side faces: connect bottom edge to top edge where visible
        # The "visible" side depends on tilt direction — upper-left edges visible
        # We'll render the side between bottom[0]-bottom[3] and top[0]-top[3]
        # (left long edge) and bottom[0]-bottom[1] / top[0]-top[1] (left short edge)

        # Determine which edges are "facing up-left" (detector side)
        # Use edge normals: if normal points roughly toward (-1,-1) it's visible
        side_polys = []
        for i in range(4):
            j = (i + 1) % 4
            # Edge midpoint normal (outward)
            edge_vec = corners_bottom[j] - corners_bottom[i]
            normal = np.array([-edge_vec[1], edge_vec[0]])
            # Dot with tilt direction (-1, -1)
            if normal[0] * (-1) + normal[1] * (-1) > 0:
                # This edge faces the detector — side face is visible
                poly = np.array([
                    corners_bottom[i],
                    corners_bottom[j],
                    corners_top[j],
                    corners_top[i],
                ])
                side_polys.append(poly)

        return {
            "top": corners_top,
            "bottom": corners_bottom,
            "sides": side_polys,
            "dx_tilt": dx_tilt,
            "dy_tilt": dy_tilt,
        }

    def _render_substrate(self, image: np.ndarray) -> None:
        """Render the substrate background with noise and gradient."""
        p = self.params
        h, w = image.shape

        # Base intensity
        image[:] = p.substrate_mean

        # Low-frequency gradient (charging / beam effect)
        if p.substrate_gradient_amplitude > 0:
            # Random smooth gradient
            grad = np.zeros((h, w), dtype=np.float64)
            # Use a few low-freq sinusoids
            for _ in range(3):
                freq_x = self.rng.uniform(0.5, 2.0) * math.pi / w
                freq_y = self.rng.uniform(0.5, 2.0) * math.pi / h
                phase_x = self.rng.uniform(0, 2 * math.pi)
                phase_y = self.rng.uniform(0, 2 * math.pi)
                amp = self.rng.uniform(0.3, 1.0) * p.substrate_gradient_amplitude
                xx = np.arange(w) * freq_x + phase_x
                yy = np.arange(h) * freq_y + phase_y
                grad += amp * np.outer(np.sin(yy), np.cos(xx))

            image[:] = np.clip(image.astype(np.float64) + grad, 0, 255).astype(np.uint8)

        # Fine-grain noise
        noise = self.rng.normal(0, p.substrate_noise_std, (h, w))
        image[:] = np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    def _render_wire(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        cx: float,
        cy: float,
        geom: dict,
    ) -> None:
        """Render a single nanowire onto the image and mask."""
        p = self.params
        polys = self._compute_wire_polygons(cx, cy, geom)

        # Intensity values for this wire (slight per-wire variation)
        top_intensity = int(np.clip(
            self.rng.normal(p.wire_top_mean, p.wire_top_std), 70, 125
        ))
        edge_bright = int(np.clip(
            self.rng.normal(p.edge_brightness_mean, p.edge_brightness_std), 160, 240
        ))
        side_intensity = int(np.clip(p.side_face_intensity + self.rng.normal(0, 5), 60, 110))

        # --- Draw side faces first (they're behind the top face) ---
        for side_poly in polys["sides"]:
            pts = np.round(side_poly).astype(np.int32)
            cv2.fillPoly(image, [pts], side_intensity)
            cv2.fillPoly(mask, [pts], 255)

        # --- Draw bottom footprint on mask (the full wire projection) ---
        bottom_pts = np.round(polys["bottom"]).astype(np.int32)
        cv2.fillPoly(mask, [bottom_pts], 255)

        # --- Draw top face ---
        top_pts = np.round(polys["top"]).astype(np.int32)
        cv2.fillPoly(image, [top_pts], top_intensity)
        cv2.fillPoly(mask, [top_pts], 255)

        # --- Draw bright edges on ALL faces ---
        # SEM edge effect: all edges glow, detector-facing edges are brighter
        top_f = polys["top"]  # float coords for anti-aliased lines

        # Top face edges
        for i in range(4):
            j = (i + 1) % 4
            pt1 = (int(round(top_f[i, 0])), int(round(top_f[i, 1])))
            pt2 = (int(round(top_f[j, 0])), int(round(top_f[j, 1])))

            # Determine if this edge faces the detector (upper-left)
            edge_vec = top_f[j] - top_f[i]
            normal = np.array([-edge_vec[1], edge_vec[0]])
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-6:
                continue
            normal = normal / norm_len

            # Detector is upper-left: direction (-1, -1) normalized
            dot = (normal[0] * (-1) + normal[1] * (-1)) / math.sqrt(2)

            # Brightness varies smoothly with facing direction
            # Detector-facing edges brightest, opposite edges dimmer but still bright
            brightness_scale = 0.75 + 0.25 * max(0, dot / 1.0)
            this_brightness = int(edge_bright * brightness_scale)
            this_brightness = min(this_brightness, 250)

            thickness = max(1, int(round(p.edge_width_px)))
            cv2.line(image, pt1, pt2, this_brightness, thickness, cv2.LINE_AA)

        # Bottom face edges (where side face meets substrate — also bright)
        bottom_f = polys["bottom"]
        for side_poly in polys["sides"]:
            # Draw the bottom edge of each visible side face
            pt1 = (int(round(side_poly[0, 0])), int(round(side_poly[0, 1])))
            pt2 = (int(round(side_poly[1, 0])), int(round(side_poly[1, 1])))
            dim_brightness = int(edge_bright * 0.6)
            cv2.line(image, pt1, pt2, dim_brightness, 1, cv2.LINE_AA)

    def _render_debris(self, image: np.ndarray) -> None:
        """Scatter small bright particles on the substrate."""
        p = self.params
        n_debris = self.rng.integers(p.num_debris_min, p.num_debris_max + 1)

        for _ in range(n_debris):
            x = self.rng.integers(0, p.image_width)
            y = self.rng.integers(0, p.image_height)
            size = self.rng.integers(1, p.debris_size_max_px + 1)
            brightness = int(np.clip(
                self.rng.normal(p.debris_brightness_mean, 20), 150, 250
            ))
            cv2.circle(image, (int(x), int(y)), size, brightness, -1, cv2.LINE_AA)

    def generate(self) -> tuple[np.ndarray, np.ndarray, dict]:
        """Generate a single synthetic SEM image with paired mask.

        Returns:
            (image, mask, metadata) where image and mask are uint8 arrays
            of shape (image_height, image_width).
        """
        p = self.params
        h, w = p.image_height, p.image_width

        image = np.zeros((h, w), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)

        # 1. Render substrate
        self._render_substrate(image)

        # 2. Sample nanowire count and positions
        # Wire counts are calibrated for 1536x1024; scale by area for other sizes
        ref_area = 1536.0 * 1024.0
        area_scale = (w * h) / ref_area
        n_min = max(1, int(p.num_wires_min * area_scale))
        n_max = max(n_min, int(p.num_wires_max * area_scale))
        n_wires = self.rng.integers(n_min, n_max + 1)
        positions = self._sample_positions(n_wires)

        # 3. Sample and render each nanowire
        wire_geometries = []
        for i in range(n_wires):
            geom = self._sample_wire_geometry()
            cx, cy = positions[i]
            self._render_wire(image, mask, cx, cy, geom)
            wire_geometries.append({
                "cx": float(cx),
                "cy": float(cy),
                **{k: float(v) for k, v in geom.items()},
            })

        # 4. Render debris
        self._render_debris(image)

        # 5. Slight Gaussian blur to soften aliasing
        image = gaussian_filter(image.astype(np.float64), sigma=0.3)
        image = np.clip(image, 0, 255).astype(np.uint8)

        # 6. Final noise
        if p.final_noise_std > 0:
            noise = self.rng.normal(0, p.final_noise_std, (h, w))
            image = np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)

        # Metadata
        coverage = mask.sum() / (255.0 * mask.size)
        metadata = {
            "num_wires": int(n_wires),
            "coverage_fraction": float(coverage),
            "image_mean": float(image.mean()),
            "image_std": float(image.std()),
            "wires": wire_geometries,
        }

        return image, mask, metadata

    def generate_patches(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        patch_size: int = 256,
        stride: int = 192,
        min_coverage: float = 0.10,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Extract patches from a full image/mask pair.

        Args:
            image: Full-size grayscale image.
            mask: Full-size binary mask.
            patch_size: Size of square patches.
            stride: Step between patch origins.
            min_coverage: Minimum fraction of non-zero mask pixels to keep a patch.
                Patches with coverage below this are discarded.

        Returns:
            List of (image_patch, mask_patch) tuples.
        """
        h, w = image.shape
        patches = []

        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                img_patch = image[y:y + patch_size, x:x + patch_size]
                mask_patch = mask[y:y + patch_size, x:x + patch_size]

                coverage = (mask_patch > 0).sum() / (patch_size * patch_size)
                if coverage >= min_coverage:
                    patches.append((img_patch.copy(), mask_patch.copy()))

        return patches
