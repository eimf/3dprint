# Image to STL: Converting 2D Images to 3D Printable Files

## The Fundamental Problem

Images are 2D — they capture color/intensity at each pixel but contain **no depth information**. A 3D print requires volume: X, Y, and Z dimensions. Converting an image to an STL file means we must somehow generate or infer the missing third dimension (depth/height).

This document covers all known approaches, tools, and techniques for solving this problem.

---

## Table of Contents

1. [Approaches Overview](#approaches-overview)
2. [Depth Generation Techniques (The Core Challenge)](#depth-generation-techniques)
3. [Tools & Libraries](#tools--libraries)
4. [Recommended Pipelines](#recommended-pipelines)
5. [3D Printing Considerations](#3d-printing-considerations)

---

## Approaches Overview

| # | Approach | Input | Output | Depth Source | Best For |
|---|----------|-------|--------|--------------|----------|
| 1 | Lithophane | Any image | 2.5D panel | Brightness→thickness (inverted) | Decorative backlit art |
| 2 | Height Map | Grayscale data | 2.5D surface | Direct pixel→height | Terrain, prepared data |
| 3 | AI Depth Estimation | Single photo | 2.5D relief | Neural network inference | Any photo→relief |
| 4 | Photogrammetry | 30-200+ photos | Full 3D mesh | Geometric triangulation | Real object scanning |
| 5 | Normal Map Integration | Normal map | 2.5D surface | Poisson integration | Game assets, material scans |
| 6 | Bas-Relief | Image + depth | Compressed 2.5D | Non-linear depth compression | Decorative plaques |
| 7 | Edge + Extrusion | Logo/line art | Prismatic 3D | None (uniform depth) | Cookie cutters, signs |
| 8 | NeRF | 50-200+ photos + poses | Full 3D mesh | Learned volumetric field | High-fidelity capture |
| 9 | Segmentation Layers | Any image | Layered 2.5D | Per-segment assignment | Illustrations, dioramas |

### Quick Decision Guide

- **I have ONE photo and want a 3D print** → AI Depth Estimation (#3) or Lithophane (#1)
- **I have a logo/text** → Edge + Extrusion (#7)
- **I have a physical object to scan** → Photogrammetry (#4)
- **I want maximum quality from photos** → NeRF (#8) or Photogrammetry (#4)
- **I have terrain/height data** → Height Map (#2)
- **I want a decorative panel** → Lithophane (#1) or Bas-Relief (#6)

---

## Depth Generation Techniques

This is the core challenge. How do we add the missing Z-dimension?

### 1. AI Monocular Depth Estimation (Recommended for Single Images)

A neural network predicts a per-pixel depth map from a single image. The network has learned 3D priors from millions of training images (perspective, occlusion, object sizes, texture gradients).

**How it works:**
```
Input: RGB image (H×W×3)
  → Neural network (encoder-decoder or Vision Transformer)
  → Output: Depth map (H×W×1)
```

**Key concepts:**
- **Relative depth**: output is proportional (correct ordering/ratios) but no absolute scale
- **Metric depth**: output in real meters (harder, fewer models support this)
- **Architecture**: typically a ViT (Vision Transformer) encoder + upsampling decoder

**Top models (2024-2025):**

| Model | Type | Speed | Quality | Metric? |
|-------|------|-------|---------|---------|
| Depth Anything V2 | ViT | Fast (real-time) | Excellent | Relative + metric variants |
| Marigold | Diffusion | Slow (30-60s) | Best edges | Relative |
| DepthPro (Apple) | Multi-scale ViT | Fast (0.3s) | Excellent | Yes (metric) |
| ZoeDepth | ViT + bins | Fast | Good | Yes (metric) |
| MiDaS v3.1 | ViT (BEiT) | Fast | Good | Relative |

**Limitations:**
- Only recovers the visible surface (2.5D, no back/occluded areas)
- Struggles with reflections, transparency, textureless surfaces
- Relative models need manual scale calibration
- Still an estimate — not ground truth

### 2. Grayscale/Brightness as Height

The simplest mapping: pixel brightness = elevation.

```
height(x,y) = pixel_intensity(x,y) / 255.0 × max_height_mm
```

- Works directly for prepared heightmap data (terrain DEMs, hand-painted depth)
- For lithophanes, invert: `height = (255 - intensity) / 255.0 × thickness`
- Apply Gaussian blur (σ=2-4 pixels) to avoid sub-printable sharp features

### 3. Multi-View Reconstruction (Photogrammetry)

The only geometrically rigorous approach — computes true depth from parallax:

```
Multiple photos → Feature matching → Camera pose estimation (SfM)
  → Dense depth per view (MVS) → Fused point cloud → Mesh
```

Requires 30-200+ overlapping photos with 60-80% overlap. Produces full 360° geometry.

### 4. Manual Depth Painting

Create a grayscale depth map manually:
- Use Photoshop/GIMP layers, each at a different gray level
- White = close to camera, Black = far (or vice versa)
- Blur edges between regions for smooth transitions
- Full artistic control but time-consuming

### 5. Depth Map → Mesh Conversion (Math)

Once you have a depth map D(x,y), convert to 3D:

```python
# For each pixel (u, v) with depth D:
X = u * scale_x
Y = v * scale_y
Z = D(u, v) * scale_z

# Connect adjacent vertices into triangles (2 per grid cell)
# Add flat base at Z=0 + side walls → watertight STL
```

---

## Tools & Libraries

### Depth Estimation (Python)

#### Depth Anything V2 (Recommended)
```bash
pip install transformers torch torchvision pillow
```
```python
from transformers import pipeline
from PIL import Image

pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Base-hf")
image = Image.open("photo.jpg")
result = pipe(image)
depth_map = result["depth"]  # PIL Image (grayscale)
depth_map.save("depth.png")
```

#### Marigold (Best edge quality)
```bash
pip install diffusers torch transformers accelerate
```
```python
import torch
from diffusers import MarigoldDepthPipeline
from PIL import Image

pipe = MarigoldDepthPipeline.from_pretrained(
    "prs-eth/marigold-depth-v1-0", torch_dtype=torch.float16
).to("cuda")
image = Image.open("photo.jpg")
output = pipe(image, num_inference_steps=10)
depth = output.prediction[0]  # numpy array
```

#### DepthPro (Apple — metric depth)
```bash
pip install transformers torch pillow
```
```python
from transformers import pipeline
from PIL import Image

pipe = pipeline("depth-estimation", model="apple/DepthPro-hf")
result = pipe(Image.open("photo.jpg"))
depth = result["depth"]  # metric depth in meters
```

#### MiDaS (Classic, reliable)
```python
import torch
model = torch.hub.load("isl-org/MiDaS", "DPT_Large")
model.eval()
# ... (see full example in tools_reference.md)
```

### Mesh Generation (Python)

#### numpy-stl (Fast STL I/O)
```bash
pip install numpy-stl
```

#### trimesh (Full mesh toolkit)
```bash
pip install trimesh[easy]
```

#### Open3D (Point cloud → mesh)
```bash
pip install open3d
```

#### stl_tools (One-liner heightmap→STL)
```bash
pip install stl_tools
```
```python
from stl_tools import numpy2stl
import numpy as np
from PIL import Image

depth = np.array(Image.open("depth.png").convert("L"), dtype=float)
numpy2stl(depth, "output.stl", scale=0.1, mask_val=0, solid=True)
```

### 3D Modeling
- **OpenSCAD**: Programmatic CAD, built-in `surface()` for heightmaps
- **Blender**: Full suite with Python API (`bpy`)
- **MeshLab/PyMeshLab**: Mesh cleaning, Poisson reconstruction
- **FreeCAD**: Parametric modeling with Python scripting

### Photogrammetry
- **COLMAP**: Gold standard SfM+MVS (BSD-3 license)
- **Meshroom**: Free GUI-based pipeline (requires NVIDIA GPU)
- **OpenMVS**: Dense reconstruction from COLMAP output

### End-to-End (Image → 3D Mesh)
- **InstantMesh**: Single image → mesh in ~10 seconds (Apache 2.0)
- **PicToMesh**: Drag-and-drop with Depth Anything

### Web Tools (No coding required)
- **3DP Rocks** (https://3dp.rocks/lithophane/): Lithophane generator
- **ItsLitho** (https://itslitho.com): Advanced lithophane maker
- **imagetostl.com**: Direct image→STL conversion

---

## Recommended Pipelines

### Pipeline A: Quick Lithophane (Easiest, No Code)

1. Go to https://3dp.rocks/lithophane/ or https://itslitho.com
2. Upload image
3. Choose shape (flat, curved, cylinder, etc.)
4. Set dimensions (height: 100mm, max thickness: 3mm, min: 0.8mm)
5. Download STL
6. Print in white/translucent PLA, 100% infill, 0.12mm layers

### Pipeline B: AI Depth Relief (Best single-image quality)

```python
"""Complete pipeline: Photo → Depth → STL"""
import numpy as np
from PIL import Image
from transformers import pipeline

# 1. Estimate depth
depth_pipe = pipeline("depth-estimation", 
                      model="depth-anything/Depth-Anything-V2-Base-hf")
image = Image.open("photo.jpg")
result = depth_pipe(image)
depth = np.array(result["depth"].resize(image.size), dtype=np.float32)

# 2. Normalize and smooth
from scipy.ndimage import gaussian_filter
depth = gaussian_filter(depth, sigma=2)  # smooth for printability
depth = (depth - depth.min()) / (depth.max() - depth.min())  # normalize 0-1

# 3. Generate mesh
h, w = depth.shape
step = max(1, max(h, w) // 500)  # limit to ~500x500 grid
depth_s = depth[::step, ::step]
h2, w2 = depth_s.shape

# Physical dimensions
print_width_mm = 100.0
print_depth_mm = 10.0  # max relief height
scale_x = print_width_mm / w2
scale_y = print_width_mm * (h2 / w2) / h2

# Top surface vertices
x, y = np.meshgrid(np.arange(w2) * scale_x, np.arange(h2) * scale_y)
top_verts = np.column_stack([x.ravel(), y.ravel(), 
                             depth_s.ravel() * print_depth_mm + 2.0])  # +2mm base

# Bottom surface (flat base)
bot_verts = np.column_stack([x.ravel(), y.ravel(), 
                             np.zeros(w2 * h2)])

# Build faces for top surface
faces = []
for row in range(h2 - 1):
    for col in range(w2 - 1):
        i = row * w2 + col
        faces.append([i, i + 1, i + w2])
        faces.append([i + 1, i + w2 + 1, i + w2])

# (Add bottom faces, side walls for watertight mesh — see full example)
import trimesh
mesh = trimesh.Trimesh(vertices=top_verts, faces=np.array(faces))
mesh.export("relief.stl")
print(f"Exported: {len(mesh.faces)} faces, {len(mesh.vertices)} vertices")
```

### Pipeline C: Photogrammetry (Real object scanning)

```bash
# 1. Take 50-200 photos of object from all angles (60-80% overlap)
# 2. Run COLMAP
colmap automatic_reconstructor \
    --workspace_path ./reconstruction \
    --image_path ./photos

# 3. Generate mesh
colmap poisson_mesher \
    --input_path ./reconstruction/dense/fused.ply \
    --output_path mesh.ply

# 4. Clean and convert to STL
python -c "
import pymeshlab
ms = pymeshlab.MeshSet()
ms.load_new_mesh('mesh.ply')
ms.meshing_remove_duplicate_faces()
ms.meshing_remove_null_faces()
ms.meshing_repair_non_manifold_edges()
ms.save_current_mesh('output.stl')
"
```

### Pipeline D: Logo/Text Extrusion

```bash
# 1. Convert image to SVG (vectorize)
# Install potrace: brew install potrace
convert logo.png logo.pbm          # ImageMagick: to bitmap
potrace logo.pbm -s -o logo.svg    # trace to SVG

# 2. Extrude in OpenSCAD
cat > logo.scad << 'EOF'
linear_extrude(height = 5)
    import("logo.svg", center = true);
EOF

openscad -o logo.stl logo.scad
```

---

## 3D Printing Considerations

### File Requirements
- **Format**: STL (binary preferred for smaller size), also 3MF, OBJ
- **Mesh**: Must be watertight (manifold) — no holes, consistent normals
- **Units**: STL has no unit metadata — convention is millimeters

### Physical Constraints

| Parameter | FDM | SLA/DLP |
|-----------|-----|---------|
| Min wall thickness | 0.8mm (2 perimeters) | 0.3-0.5mm |
| Min feature height | 0.1-0.2mm (layer height) | 0.025-0.05mm |
| XY resolution | ~0.4mm (nozzle) | ~0.05mm |
| Depth levels (5mm range) | ~25-50 | ~100-200 |
| Typical max size | 220×220×250mm | 130×80×150mm |

### Mesh Quality Checklist
- [ ] Watertight (no boundary edges)
- [ ] Consistent normals (all pointing outward)
- [ ] No self-intersections
- [ ] No degenerate faces (zero-area triangles)
- [ ] Reasonable polygon count (<500K for FDM slicers)
- [ ] Minimum base thickness ≥ 1-2mm
- [ ] All features above minimum printable size

### Print Settings for Depth Reliefs
- **Layer height**: 0.1-0.12mm (captures depth detail)
- **Infill**: 20-40% for solid relief, 100% for lithophanes
- **Perimeters**: 3-4 for structural integrity
- **Material**: PLA (easy), PETG (durable), white/translucent for lithophanes
- **Orientation**: flat (best Z detail) or vertical (less support needed)

---

## Project Structure

```
~/ws/3dprint/
├── README.md                    # This file
├── approaches.md                # Detailed approach descriptions
├── tools_reference.md           # Complete tools & code reference
├── depth_techniques.md          # Technical depth on depth generation
├── examples/
│   └── depth_to_stl.py         # Working example script
└── requirements.txt             # Python dependencies
```

---

## Quick Start

```bash
cd ~/ws/3dprint
pip install -r requirements.txt
python examples/depth_to_stl.py --input photo.jpg --output relief.stl
```

---

## References

- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2
- Marigold: https://github.com/prs-eth/marigold
- DepthPro: https://github.com/apple/ml-depth-pro
- MiDaS: https://github.com/isl-org/MiDaS
- trimesh: https://github.com/mikedh/trimesh
- numpy-stl: https://github.com/WoLpH/numpy-stl
- Open3D: https://github.com/isl-org/Open3D
- COLMAP: https://github.com/colmap/colmap
- InstantMesh: https://github.com/TencentARC/InstantMesh
- OpenSCAD: https://openscad.org
