# Depth Generation Techniques: Technical Deep Dive

The core challenge of image-to-STL: a 2D image is a projection that irreversibly discards depth. This document explains the mathematics and engineering behind recovering or generating that depth.

---

## 1. AI Monocular Depth Estimation — How It Works

### The Learning Problem

The network learns a mapping `f: ℝ^(H×W×3) → ℝ^(H×W)` from RGB pixels to per-pixel depth.

**What the network learns as priors:**
- Perspective convergence (parallel lines → vanishing point = far)
- Relative object sizes (people are ~1.7m, cars ~4m)
- Occlusion (occluding object is in front)
- Texture gradients (finer texture = farther)
- Atmospheric perspective (hazy/blue-shifted = far)
- Gravity/ground plane assumptions
- Semantic knowledge (sky is far, floor is close)

### Training Losses

**Scale-invariant loss** (handles datasets with different depth scales):
```
L_si = (1/n) Σ(log d̂_i - log d_i)² - (λ/n²)(Σ(log d̂_i - log d_i))²
```

**Gradient loss** (enforce sharp edges):
```
L_grad = Σ |∇_x(d̂ - d)| + |∇_y(d̂ - d)|
```

**Normal loss** (enforce surface consistency):
```
L_normal = Σ (1 - cos(n̂_i, n_i))
```
where normals are derived from depth gradients.

### Encoder Architectures

**Vision Transformer (ViT):**
- Split image into patches (14×14 or 16×16 pixels)
- Linear embedding of each patch → token
- Positional encoding added (learned or sinusoidal)
- Self-attention at every layer: O(N²) where N = number of patches
- Key advantage: global context from layer 1 (CNNs need deep stacking for large receptive field)

**DPT Decoder (Dense Prediction Transformer):**
- Reassembles tokens from multiple encoder layers (e.g., layers 4, 8, 12, 16)
- Each layer provides different level of abstraction
- Progressive fusion: coarse features guide, fine features add detail
- Final: pixel-level prediction via bilinear upsampling + conv

### Depth Anything V2 Training Strategy

```
Phase 1: Train teacher model on labeled data (595K images)
  - Synthetic data (Hypersim, Virtual KITTI, etc.)
  - Real data with depth sensors (NYUv2, KITTI, etc.)

Phase 2: Pseudo-label 62M unlabeled images
  - Use teacher to predict depth for internet images
  - Filter unreliable predictions

Phase 3: Train student model on labeled + pseudo-labeled
  - DINOv2 ViT backbone (frozen in v2)
  - DPT decoder trained on all data
  - Scale and shift invariant loss
```

### Marigold — Diffusion-Based Depth

Unlike direct regression, Marigold formulates depth as a denoising problem:

```
Given image x:
  1. Encode x with VAE encoder → latent z_x
  2. Sample noise ε ~ N(0, I) at timestep T
  3. Iteratively denoise: z_t → z_{t-1} → ... → z_0
     - Each step: U-Net predicts noise, conditioned on z_x via cross-attention
  4. Decode z_0 with VAE decoder → depth map d
```

Why this works: Stable Diffusion learned rich 3D priors during training on billions of images. Fine-tuning only on synthetic depth (Hypersim) unlocks these priors for depth estimation.

### Accuracy Metrics

| Model | AbsRel ↓ | δ₁ (< 1.25) ↑ | RMSE ↓ |
|-------|----------|----------------|--------|
| Depth Anything V2 Large | 0.056 | 0.972 | 2.13 |
| Marigold (ensemble) | 0.055 | 0.968 | 2.21 |
| DepthPro | 0.054 | 0.971 | 2.07 |
| MiDaS v3.1 Large | 0.075 | 0.951 | 2.85 |

*(Numbers approximate, dataset-dependent — NYUv2 / KITTI benchmarks)*

---

## 2. Depth Map to 3D Mesh — The Math

### From Depth Map to 3D Coordinates

For a depth map D(u,v) captured by a camera with intrinsics:
```
fx, fy = focal lengths (pixels)
cx, cy = principal point (image center)
```

Each pixel (u, v) back-projects to 3D:
```
X = (u - cx) × D(u,v) / fx
Y = (v - cy) × D(u,v) / fy
Z = D(u,v)
```

For a heightmap (no camera model, direct mapping):
```
X = u × scale_x
Y = v × scale_y
Z = D(u,v) × scale_z
```

### Grid Mesh Triangulation

For an H×W depth map, create a mesh with:
- **Vertices**: H × W points
- **Faces**: 2 × (H-1) × (W-1) triangles

```
For each grid cell (row, col):
  v0 = (row, col)       v1 = (row, col+1)
  v2 = (row+1, col)     v3 = (row+1, col+1)
  
  Triangle A: v0, v1, v2
  Triangle B: v1, v3, v2
```

Normal for each triangle face:
```
n = normalize((v1 - v0) × (v2 - v0))
```

### Making Meshes Watertight

An open surface (just the top face) is NOT printable. Must be closed:

```
Watertight mesh = Top surface + Bottom face + 4 Side walls

Bottom face: all edge vertices projected to z=0, triangulated as flat rectangle
Side walls: connect each edge vertex of top to corresponding bottom vertex
```

Result satisfies the Euler formula for a closed surface: V - E + F = 2

### Poisson Surface Reconstruction

For point clouds (from photogrammetry, depth fusion):

**Input**: Points P_i with normals n_i

**Goal**: Find indicator function χ (1 inside, 0 outside) whose gradient near surface matches normals.

**Formulation**: 
```
minimize ∫ |∇χ - V|² dΩ
```
where V is the vector field from oriented normals.

Taking divergence: `∇²χ = ∇·V` (Poisson equation)

**Solution**: Adaptive octree discretization + multigrid solver. Extract isosurface at χ = 0.5.

### Marching Cubes (for volumetric data)

For implicit functions / TSDF:
1. Evaluate scalar field on voxel grid corners
2. Each cube has 8 corners → 2⁸ = 256 configurations
3. Lookup table gives triangle configuration for each case
4. Interpolate vertex positions along edges where surface crosses:
   ```
   p = p_a + (iso - f(p_a)) / (f(p_b) - f(p_a)) × (p_b - p_a)
   ```

---

## 3. Smoothing & Filtering for Printability

### Problem
Raw depth maps have per-pixel noise that creates microscopic "teeth" — features smaller than the printer can resolve, causing artifacts.

### Gaussian Blur
```
D_smooth(x,y) = D(x,y) * G(σ)
G(x,y) = (1/(2πσ²)) × exp(-(x²+y²)/(2σ²))
```
- σ = 1-2: light smoothing (preserves detail)
- σ = 3-5: moderate (good for FDM)
- σ > 5: heavy (only for very coarse prints)

Rule of thumb: σ in pixels should match ~1-2× the nozzle diameter in pixel-equivalent units.

### Bilateral Filter (Edge-preserving)
```
D_bf(x,y) = (1/W) Σ G_spatial(||p-q||) × G_range(|D(p)-D(q)|) × D(q)
```
Smooths flat areas but preserves edges — ideal for depth maps where object boundaries should stay sharp.

### Mesh Decimation Post-Filtering

After mesh generation, reduce triangle count:
- **Quadric Error Metrics**: collapse edges with lowest geometric error
- Target: 100K-500K triangles for typical prints
- Preserves high-curvature areas, simplifies flat regions

---

## 4. Resolution & Print Quality Mapping

### Depth Resolution

For a depth map with 8-bit values (0-255) mapped to max_height mm:
```
Z resolution = max_height / 255 levels
```
- 5mm max height → 0.02mm per level (excellent, matches SLA layer height)
- 10mm max height → 0.04mm per level (good)
- 20mm max height → 0.08mm per level (acceptable for FDM)

For 16-bit depth maps: 65536 levels → virtually unlimited Z resolution.

### XY Resolution

```
pixel_size_mm = print_width_mm / image_width_px
```
- 100mm print from 500px image → 0.2mm/pixel (good for FDM)
- 100mm print from 1000px image → 0.1mm/pixel (good for SLA)
- 100mm print from 4000px image → 0.025mm/pixel (overkill for most printers)

**Downsampling guideline**: reduce image to where pixel size ≥ printer XY resolution before mesh generation. This dramatically reduces mesh size without losing printable detail.

### Triangle Budget

| Image Size | Triangles (grid mesh) | Practical? |
|------------|----------------------|------------|
| 100×100 | ~20K | Fine |
| 250×250 | ~125K | Fine |
| 500×500 | ~500K | Good |
| 1000×1000 | ~2M | Decimate |
| 2000×2000 | ~8M | Must decimate |

Target for slicer: 100K-500K faces. Most slicers struggle above 1M.

---

## 5. Multi-View Depth — The Geometry

### Epipolar Constraint

For two cameras with fundamental matrix F:
```
p₂ᵀ F p₁ = 0
```
Point p₁ in image 1 → corresponding point p₂ must lie on epipolar line l₂ = F p₁ in image 2.

This reduces 2D search to 1D search along a line, making dense matching tractable.

### Triangulation

Given matched points p₁, p₂ and camera matrices P₁, P₂:
```
p₁ = P₁ × X   (X is 3D point in homogeneous coords)
p₂ = P₂ × X

Solve via SVD: minimize |A × X| subject to |X| = 1
where A encodes the projection equations from all views.
```

### Depth Uncertainty

```
σ_Z ≈ Z² × σ_pixel / (f × B)
```
- Larger baseline B → better depth precision
- Closer object (smaller Z) → better precision
- Longer focal length → better precision (but narrower FOV)

---

## 6. Practical Depth-to-STL Parameters

### Recommended Settings by Use Case

**Photo relief (wall art):**
- Depth model: Depth Anything V2 Large
- Smooth: bilateral filter (σ_space=5, σ_range=50)
- Max depth: 5-8mm
- Base: 2mm flat
- Size: 100-150mm
- Print: PLA, 0.12mm layers

**Lithophane:**
- No depth model needed (brightness = thickness)
- Min thickness: 0.8mm, Max: 3.2mm
- Size: 80-120mm
- Print: White PLA, 100% infill, 0.12mm layers, backlit

**Terrain model:**
- Input: DEM/heightmap (16-bit preferred)
- Max height: scale to 10-30mm for visibility
- Vertical exaggeration: 1.5-3× typical
- Size: 150-200mm
- Print: PLA, 15% infill, 0.2mm layers

**Object scan (photogrammetry):**
- 50-200 photos, diffuse lighting
- COLMAP → Poisson reconstruction
- Clean: PyMeshLab (repair + decimate to 200K faces)
- Scale: measure real object, apply in slicer
- Print: material depends on purpose
