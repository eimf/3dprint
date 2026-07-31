# Image-to-STL Approaches: Detailed Technical Reference

---

## 1. Lithophanes

### Concept
A lithophane encodes image data as varying material thickness. When backlit, thin areas appear bright (light passes through) and thick areas appear dark (light is blocked). The brightness-to-thickness mapping is inverted.

### Pipeline
1. Load image → convert to grayscale
2. Map pixel values: `thickness = min_t + (max_t - min_t) × (1 - intensity/255)`
3. Generate mesh: each pixel → vertex at (x, y, thickness)
4. Triangulate surface + add flat back + side walls
5. Export watertight STL

### Parameters
- Min thickness: 0.8mm (light passes through = white)
- Max thickness: 3.0-3.5mm (blocks light = black)
- Physical size: typically 80-150mm per side
- Pixel-to-mm ratio: determines resolution

### Printing
- Material: White PLA or translucent PETG
- Infill: 100% (must be solid for light blocking)
- Layer height: 0.1-0.12mm for detail
- Orientation: vertical (layers parallel to image rows) gives best results
- Post-processing: sand if needed, backlight with LEDs

---

## 2. Grayscale Height Maps

### Concept
Each pixel's brightness directly becomes a physical height. Pure black = base level (z=0), pure white = maximum height (z=max). Creates a terrain-like 2.5D surface.

### Pipeline
1. Load grayscale image (or convert to grayscale)
2. Optional: apply gamma correction to reshape the height distribution
3. Map: `height(x,y) = (pixel_value / 255.0)^γ × max_height`
4. Create vertex grid, triangulate
5. Add base plate + walls for watertight mesh
6. Export STL

### When to Use
- Input is actual height data (DEM, LIDAR scans)
- Hand-painted heightmaps for custom surfaces
- Scientific data visualization as physical objects
- Prepared grayscale art specifically designed for this

### Key Parameters
- Gamma (γ): 1.0=linear, <1=emphasize darks, >1=emphasize lights
- Max height: physical height range in mm
- Smoothing sigma: blur to avoid sub-printable features

---

## 3. AI Monocular Depth Estimation

### Concept
A deep neural network predicts a depth map from a single image. The network learned from millions of image-depth pairs to recognize 3D structure from 2D cues (perspective, occlusion, texture gradients, known object sizes).

### Architecture (Depth Anything V2)
```
Image (H×W×3)
  → Patch Embedding (split into 14×14 or 16×16 patches)
  → Vision Transformer Encoder (DINOv2 backbone)
    - Self-attention captures global relationships
    - Each layer has full receptive field
  → DPT Decoder (reassemble tokens at multiple resolutions)
    - Fuse features from encoder layers 4, 8, 12, 16
    - Progressive upsampling with skip connections
  → Depth Head (1×1 conv → per-pixel depth)
  → Output: Depth map (H×W×1)
```

### Relative vs Metric Depth
- **Relative**: d̂ = α × d_true + β (unknown scale/shift). Correct ordering but no absolute units.
- **Metric**: d̂ in meters. Models: ZoeDepth, DepthPro, Metric3D, Depth Anything V2 (metric variant)

### Pipeline
1. Load image
2. Run through depth model → raw depth map
3. Post-process: normalize [0,1], apply bilateral filter (smooth while preserving edges)
4. Scale to physical dimensions
5. Generate mesh from depth grid
6. Add base, walls → watertight STL

### Model Selection Guide
| Scenario | Recommended Model | Why |
|----------|-------------------|-----|
| Quick, good quality | Depth Anything V2 (Base) | Fast, accurate, easy setup |
| Best edge sharpness | Marigold | Diffusion-based, sharp boundaries |
| Need real-world meters | DepthPro or ZoeDepth | Metric output |
| Resource-constrained | Depth Anything V2 (Small) | 24.8M params, mobile-friendly |
| Maximum detail | Depth Anything V2 (Giant) | 1.3B params, best accuracy |

---

## 4. Photogrammetry (Multi-View Stereo)

### Concept
Photograph an object from many angles. Triangulate 3D points from parallax (the shift of features between viewpoints). Mathematically rigorous — the only approach that *computes* rather than *estimates* true 3D.

### Pipeline
```
Photos (30-200+)
  → Feature Detection (SIFT, SuperPoint)
  → Feature Matching across pairs
  → Structure from Motion (camera poses + sparse points)
  → Multi-View Stereo (dense depth per view)
  → Point Cloud Fusion
  → Surface Reconstruction (Poisson)
  → Mesh Cleanup
  → STL Export
```

### Photography Requirements
- 60-80% overlap between adjacent shots
- Consistent, diffuse lighting (avoid harsh shadows/specular)
- Textured surfaces (featureless areas cannot be matched)
- Multiple orbits at different heights for full coverage
- 30+ images minimum, 100-200 for best results

### Accuracy
- Sub-millimeter achievable with proper setup
- Error: σ_3D ≈ Z² / (B × f) × σ_pixel
  - Z = object distance
  - B = camera baseline
  - f = focal length in pixels
  - σ_pixel = feature matching precision (~0.5px)

---

## 5. Normal Map Integration

### Concept
A normal map stores surface orientation (nx, ny, nz) as RGB. Since normals are the gradient of depth, we can *integrate* them to recover the height field.

### Math
```
Given normal n = (nx, ny, nz) at each pixel:
  ∂z/∂x = -nx/nz   (surface gradient in x)
  ∂z/∂y = -ny/nz   (surface gradient in y)

Solve Poisson equation: ∇²z = ∂(-nx/nz)/∂x + ∂(-ny/nz)/∂y
Method: FFT-based solver or iterative relaxation
```

### Use Cases
- Converting game asset normal maps to printable geometry
- Photometric stereo output (capture under multiple light directions)
- Adding fine surface detail to coarse depth maps

### Limitations
- Integration drift (low-frequency errors accumulate)
- Requires actual normal map input (not available for arbitrary photos)
- Only 2.5D (height field, no overhangs)

---

## 6. Bas-Relief

### Concept
Compress full 3D depth into a shallow relief that *perceptually* appears 3D due to preserved local gradients. The human visual system prioritizes local curvature over absolute depth.

### Depth Compression Methods

**Linear compression:**
```
z_relief = z_original × compression_factor  (e.g., 0.1 = 10:1 compression)
```

**Gradient-domain compression (Weyrich et al.):**
1. Compute gradient field of depth map: ∇D = (∂D/∂x, ∂D/∂y)
2. Attenuate large gradients: ∇D' = ∇D × attenuation(|∇D|)
3. Integrate compressed gradients: solve ∇²D' = div(∇D')
4. Result preserves local detail while flattening global depth

**Adaptive compression:**
- Foreground: less compression (preserve detail)
- Background: heavy compression (flatten)
- Controlled by a segmentation mask or depth threshold

---

## 7. Edge Detection + Extrusion

### Concept
Extract outlines/contours from an image, vectorize them, and extrude uniformly into 3D. Creates silhouette-based prismatic objects.

### Pipeline
1. Preprocess: grayscale → threshold or Canny edge detection
2. Find contours (OpenCV) or trace to vector (potrace)
3. Convert to SVG paths
4. Extrude paths to specified depth in 3D (OpenSCAD, Blender)
5. Export STL

### Best for: logos, text, cookie cutters, stamps, simple shapes

---

## 8. Neural Radiance Fields (NeRF)

### Concept
Train a neural network to represent a scene as a continuous volumetric function: given any 3D position (x,y,z) and viewing direction (θ,φ), output color and density. Extract mesh via Marching Cubes on the density field.

### Pipeline
1. Capture 50-200+ images
2. Estimate camera poses (COLMAP)
3. Train NeRF (minutes with Instant-NGP, hours with original)
4. Query density grid
5. Marching Cubes → mesh
6. Clean up and export STL

### Modern variants
- **Instant-NGP**: Hash grid encoding, trains in seconds
- **3D Gaussian Splatting**: Gaussians instead of volumetric, faster rendering
- **NeuralAngelo**: SDF-based, best surface quality for mesh extraction

---

## 9. Image Segmentation + Layered Extrusion

### Concept
Segment image into distinct regions (using AI like SAM/Segment Anything), assign each a depth layer, extrude each segment independently. Creates a layered diorama effect.

### Pipeline
1. Run segmentation model (SAM, Mask R-CNN, DeepLab)
2. Optionally run depth estimation to order segments by distance
3. Assign Z-height per segment (background=0, mid=2mm, foreground=4mm)
4. Extract contour of each segment → extrude to assigned height
5. Stack/union layers
6. Add base plate
7. Export STL

### Best for: illustrations, cartoon art, multi-color prints, paper-cut style art
