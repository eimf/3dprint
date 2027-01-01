"""
depth_to_stl.py — Convert a 2D image to a 3D-printable STL file.

Uses AI depth estimation (Depth Anything V2) to generate depth from a single
image, then converts the depth map to a watertight mesh suitable for 3D printing.

Usage:
    python depth_to_stl.py --input photo.jpg --output relief.stl
    python depth_to_stl.py --input photo.jpg --output relief.stl --max-depth 8 --width 120
    python depth_to_stl.py --input photo.jpg --output relief.stl --mode lithophane

Requirements:
    pip install -r requirements.txt
"""

import argparse
import sys
import numpy as np
from PIL import Image


def estimate_depth(image_path: str, model_size: str = "base") -> np.ndarray:
    """Estimate depth from a single image using Depth Anything V2."""
    from transformers import pipeline

    model_name = f"depth-anything/Depth-Anything-V2-{model_size.capitalize()}-hf"
    print(f"Loading depth model: {model_name}")
    pipe = pipeline("depth-estimation", model=model_name)

    image = Image.open(image_path).convert("RGB")
    print(f"Input image: {image.size[0]}×{image.size[1]}")

    print("Estimating depth...")
    result = pipe(image)
    depth = np.array(result["depth"].resize(image.size), dtype=np.float32)

    # Normalize to [0, 1]
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return depth


def smooth_depth(depth: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Apply bilateral-like smoothing to depth map for printability."""
    from scipy.ndimage import gaussian_filter

    # Gaussian smoothing — simple and effective
    # For edge-preserving, use OpenCV's bilateralFilter instead
    return gaussian_filter(depth, sigma=sigma)


def depth_to_mesh_relief(
    depth: np.ndarray,
    width_mm: float = 100.0,
    max_depth_mm: float = 5.0,
    base_mm: float = 2.0,
    max_vertices: int = 500,
):
    """Convert depth map to a watertight relief mesh."""
    import trimesh

    h, w = depth.shape

    if min(h, w, max_vertices) < 2:
        raise ValueError("A mesh requires at least two samples per axis")

    # Keep both edges when reducing the grid, including the last pixel.
    ratio = min(1.0, max_vertices / max(h, w))
    h2, w2 = max(2, round(h * ratio)), max(2, round(w * ratio))
    rows = np.linspace(0, h - 1, h2).round().astype(int)
    cols = np.linspace(0, w - 1, w2).round().astype(int)
    depth_s = depth[np.ix_(rows, cols)]

    # Grid vertices include both endpoints of each physical dimension.
    height_mm = width_mm * h / w
    x, y = np.meshgrid(np.linspace(0, width_mm, w2), np.linspace(0, height_mm, h2))
    z_top = depth_s * max_depth_mm + base_mm

    top_verts = np.column_stack([x.ravel(), y.ravel(), z_top.ravel()])

    # Bottom surface vertices (flat base at z=0)
    bot_verts = np.column_stack([x.ravel(), y.ravel(), np.zeros(w2 * h2)])

    # All vertices: top surface first, then bottom
    n_top = len(top_verts)
    vertices = np.vstack([top_verts, bot_verts])

    faces = []

    # Top surface faces (normal pointing up)
    for row in range(h2 - 1):
        for col in range(w2 - 1):
            i = row * w2 + col
            faces.append([i, i + 1, i + w2])
            faces.append([i + 1, i + w2 + 1, i + w2])

    # Bottom surface faces (normal pointing down — reversed winding)
    for row in range(h2 - 1):
        for col in range(w2 - 1):
            i = row * w2 + col + n_top
            faces.append([i, i + w2, i + 1])
            faces.append([i + 1, i + w2, i + w2 + 1])

    # Side walls — connect edges of top and bottom surfaces
    # Left edge (col=0)
    for row in range(h2 - 1):
        t0, t1 = row * w2, (row + 1) * w2
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, t1, b0])
        faces.append([t1, b1, b0])

    # Right edge (col=w2-1)
    for row in range(h2 - 1):
        t0, t1 = row * w2 + (w2 - 1), (row + 1) * w2 + (w2 - 1)
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, b0, t1])
        faces.append([t1, b0, b1])

    # Top edge (row=0)
    for col in range(w2 - 1):
        t0, t1 = col, col + 1
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, b0, t1])
        faces.append([t1, b0, b1])

    # Bottom edge (row=h2-1)
    for col in range(w2 - 1):
        t0, t1 = (h2 - 1) * w2 + col, (h2 - 1) * w2 + col + 1
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, t1, b0])
        faces.append([t1, b1, b0])

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces))

    print(f"Mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    print(f"Physical size: {width_mm:.1f} × {height_mm:.1f} × {z_top.max():.1f} mm")
    print(f"Watertight: {mesh.is_watertight}")

    return mesh


def depth_to_mesh_lithophane(
    image_path: str,
    width_mm: float = 100.0,
    min_thickness_mm: float = 0.8,
    max_thickness_mm: float = 3.2,
    max_vertices: int = 500,
):
    """Convert image to lithophane mesh (brightness → thickness, inverted)."""
    with Image.open(image_path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32)

    # White is the minimum thickness and black the maximum, even for flat images.
    return depth_to_mesh_relief(
        1.0 - gray / 255.0,
        width_mm=width_mm,
        max_depth_mm=max_thickness_mm - min_thickness_mm,
        base_mm=min_thickness_mm,
        max_vertices=max_vertices,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Convert a 2D image to a 3D-printable STL file"
    )
    parser.add_argument("--input", "-i", required=True, help="Input image path")
    parser.add_argument("--output", "-o", default="output.stl", help="Output STL path")
    parser.add_argument(
        "--mode",
        choices=["relief", "lithophane"],
        default="relief",
        help="Conversion mode: 'relief' (AI depth) or 'lithophane' (brightness→thickness)",
    )
    parser.add_argument("--width", type=float, default=100.0, help="Print width in mm")
    parser.add_argument(
        "--max-depth", type=float, default=5.0, help="Max relief depth in mm"
    )
    parser.add_argument(
        "--base", type=float, default=2.0, help="Base thickness in mm (relief mode)"
    )
    parser.add_argument(
        "--smooth", type=float, default=2.0, help="Smoothing sigma (0=none)"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=500,
        help="Max grid resolution (vertices per side)",
    )
    parser.add_argument(
        "--model-size",
        choices=["small", "base", "large"],
        default="base",
        help="Depth model size (relief mode)",
    )

    args = parser.parse_args()

    if args.mode == "relief":
        # AI depth estimation pipeline
        depth = estimate_depth(args.input, model_size=args.model_size)

        if args.smooth > 0:
            print(f"Smoothing (σ={args.smooth})...")
            depth = smooth_depth(depth, sigma=args.smooth)

        mesh = depth_to_mesh_relief(
            depth,
            width_mm=args.width,
            max_depth_mm=args.max_depth,
            base_mm=args.base,
            max_vertices=args.resolution,
        )

    elif args.mode == "lithophane":
        mesh = depth_to_mesh_lithophane(
            args.input,
            width_mm=args.width,
            max_vertices=args.resolution,
        )

    # Export
    mesh.export(args.output)
    print(f"\n✓ Saved: {args.output}")
    print(f"  Ready to slice in Cura/PrusaSlicer and print!")


if __name__ == "__main__":
    main()
