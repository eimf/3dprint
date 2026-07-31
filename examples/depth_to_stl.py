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

    # Subsample if too large
    step = max(1, max(h, w) // max_vertices)
    depth_s = depth[::step, ::step]
    h2, w2 = depth_s.shape
    print(f"Mesh grid: {w2}×{h2} ({w2*h2} vertices, ~{2*(w2-1)*(h2-1)} faces)")

    # Physical dimensions
    scale_x = width_mm / w2
    scale_y = width_mm * (h2 / w2) / h2
    height_mm = width_mm * (h2 / w2)

    # Create top surface vertices
    x, y = np.meshgrid(np.arange(w2) * scale_x, np.arange(h2) * scale_y)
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
            faces.append([i, i + w2, i + 1])
            faces.append([i + 1, i + w2, i + w2 + 1])

    # Bottom surface faces (normal pointing down — reversed winding)
    for row in range(h2 - 1):
        for col in range(w2 - 1):
            i = row * w2 + col + n_top
            faces.append([i, i + 1, i + w2])
            faces.append([i + 1, i + w2 + 1, i + w2])

    # Side walls — connect edges of top and bottom surfaces
    # Left edge (col=0)
    for row in range(h2 - 1):
        t0, t1 = row * w2, (row + 1) * w2
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, b0, t1])
        faces.append([t1, b0, b1])

    # Right edge (col=w2-1)
    for row in range(h2 - 1):
        t0, t1 = row * w2 + (w2 - 1), (row + 1) * w2 + (w2 - 1)
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, t1, b0])
        faces.append([t1, b1, b0])

    # Top edge (row=0)
    for col in range(w2 - 1):
        t0, t1 = col, col + 1
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, t1, b0])
        faces.append([t1, b1, b0])

    # Bottom edge (row=h2-1)
    for col in range(w2 - 1):
        t0, t1 = (h2 - 1) * w2 + col, (h2 - 1) * w2 + col + 1
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, b0, t1])
        faces.append([t1, b0, b1])

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces))

    print(f"Mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    print(f"Physical size: {width_mm:.1f} × {height_mm:.1f} × {max_depth_mm + base_mm:.1f} mm")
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
    import trimesh

    # Load as grayscale
    img = np.array(Image.open(image_path).convert("L"), dtype=np.float32)
    h, w = img.shape

    # Subsample
    step = max(1, max(h, w) // max_vertices)
    img_s = img[::step, ::step]
    h2, w2 = img_s.shape

    # Invert: white (255) → thin, black (0) → thick
    thickness = min_thickness_mm + (max_thickness_mm - min_thickness_mm) * (1.0 - img_s / 255.0)

    print(f"Lithophane grid: {w2}×{h2}")
    print(f"Thickness range: {min_thickness_mm}-{max_thickness_mm}mm")

    # Use the same mesh builder as relief but with thickness as Z
    depth_normalized = (thickness - thickness.min()) / (thickness.max() - thickness.min())
    max_depth = max_thickness_mm - min_thickness_mm

    # Build mesh using the relief function with 0 base (lithophane has min_thickness as base)
    scale_x = width_mm / w2
    scale_y = width_mm * (h2 / w2) / h2

    x, y = np.meshgrid(np.arange(w2) * scale_x, np.arange(h2) * scale_y)
    z_top = thickness

    top_verts = np.column_stack([x.ravel(), y.ravel(), z_top.ravel()])
    bot_verts = np.column_stack([x.ravel(), y.ravel(), np.zeros(w2 * h2)])

    n_top = len(top_verts)
    vertices = np.vstack([top_verts, bot_verts])

    faces = []

    # Top surface
    for row in range(h2 - 1):
        for col in range(w2 - 1):
            i = row * w2 + col
            faces.append([i, i + w2, i + 1])
            faces.append([i + 1, i + w2, i + w2 + 1])

    # Bottom surface
    for row in range(h2 - 1):
        for col in range(w2 - 1):
            i = row * w2 + col + n_top
            faces.append([i, i + 1, i + w2])
            faces.append([i + 1, i + w2 + 1, i + w2])

    # Side walls
    for row in range(h2 - 1):
        t0, t1 = row * w2, (row + 1) * w2
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, b0, t1])
        faces.append([t1, b0, b1])
    for row in range(h2 - 1):
        t0, t1 = row * w2 + (w2 - 1), (row + 1) * w2 + (w2 - 1)
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, t1, b0])
        faces.append([t1, b1, b0])
    for col in range(w2 - 1):
        t0, t1 = col, col + 1
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, t1, b0])
        faces.append([t1, b1, b0])
    for col in range(w2 - 1):
        t0, t1 = (h2 - 1) * w2 + col, (h2 - 1) * w2 + col + 1
        b0, b1 = t0 + n_top, t1 + n_top
        faces.append([t0, b0, t1])
        faces.append([t1, b0, b1])

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces))
    height_mm = width_mm * (h2 / w2)
    print(f"Physical size: {width_mm:.1f} × {height_mm:.1f} × {max_thickness_mm:.1f} mm")
    print(f"Watertight: {mesh.is_watertight}")

    return mesh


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
