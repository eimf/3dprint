# Tools & Libraries Reference

Complete inventory of tools for the image-to-STL pipeline.

---

## Depth Estimation Models

### Depth Anything V2 (Recommended)
- **Source**: https://github.com/DepthAnything/Depth-Anything-V2
- **License**: Apache 2.0
- **Models**: Small (25M), Base (97M), Large (335M), Giant (1.3B params)
- **Output**: Relative depth (+ metric variants available)
- **Speed**: Real-time on GPU

```bash
pip install transformers torch torchvision pillow
```
```python
from transformers import pipeline
from PIL import Image

pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Base-hf")
result = pipe(Image.open("input.jpg"))
depth_map = result["depth"]  # PIL grayscale image
```

### Marigold (Best quality, slower)
- **Source**: https://github.com/prs-eth/marigold
- **License**: Apache 2.0
- **Architecture**: Fine-tuned Stable Diffusion
- **Output**: Affine-invariant depth, extremely sharp edges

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
output = pipe(Image.open("input.jpg"), num_inference_steps=10)
depth = output.prediction[0]  # numpy array [0, 1]
```

### DepthPro (Apple — metric depth, sharp)
- **Source**: https://github.com/apple/ml-depth-pro
- **License**: Apple Sample Code License
- **Output**: Metric depth in meters, 2.25 megapixel resolution

```python
from transformers import pipeline
pipe = pipeline("depth-estimation", model="apple/DepthPro-hf")
result = pipe(Image.open("input.jpg"))
# result["depth"] is metric (meters)
```

### ZoeDepth (Metric depth)
- **Source**: https://github.com/isl-org/ZoeDepth
- **License**: MIT
- **Output**: Metric depth (meters) for indoor and outdoor

```python
import torch
model = torch.hub.load("isl-org/ZoeDepth", "ZoeD_NK", pretrained=True)
model.eval()
depth = model.infer_pil(Image.open("input.jpg"))  # meters
```

### MiDaS v3.1 (Classic, reliable)
- **Source**: https://github.com/isl-org/MiDaS
- **License**: MIT (archived Dec 2024)
- **Output**: Relative inverse depth

```python
import torch
model = torch.hub.load("isl-org/MiDaS", "DPT_Large")
model.eval()
transforms = torch.hub.load("isl-org/MiDaS", "transforms")
transform = transforms.dpt_transform

import cv2
img = cv2.cvtColor(cv2.imread("input.jpg"), cv2.COLOR_BGR2RGB)
input_batch = transform(img).unsqueeze(0)
with torch.no_grad():
    depth = model(input_batch)
depth = torch.nn.functional.interpolate(
    depth.unsqueeze(1), size=img.shape[:2], mode="bicubic"
).squeeze().cpu().numpy()
```

---

## Mesh Generation & STL Export

### trimesh (Recommended — full toolkit)
- **License**: MIT
- **Features**: Load/export STL/OBJ/PLY, booleans, repair, voxelization

```bash
pip install trimesh[easy]
```
```python
import trimesh
import numpy as np

# Create mesh from depth array
def depth_to_mesh(depth, scale_xy=0.1, scale_z=10.0):
    h, w = depth.shape
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    vertices = np.column_stack([
        x.ravel() * scale_xy,
        y.ravel() * scale_xy,
        depth.ravel() * scale_z
    ])
    
    faces = []
    for row in range(h - 1):
        for col in range(w - 1):
            i = row * w + col
            faces.append([i, i + 1, i + w])
            faces.append([i + 1, i + w + 1, i + w])
    
    return trimesh.Trimesh(vertices=vertices, faces=np.array(faces))

mesh = depth_to_mesh(depth_array)
mesh.export("output.stl")
```

### numpy-stl (Fast, lightweight)
- **License**: BSD-3
- **Features**: Fast NumPy-based STL read/write

```bash
pip install numpy-stl
```
```python
from stl import mesh as stl_mesh
import numpy as np

# Create from vertices and faces
your_mesh = stl_mesh.Mesh(np.zeros(num_faces, dtype=stl_mesh.Mesh.dtype))
for i, face in enumerate(faces):
    for j in range(3):
        your_mesh.vectors[i][j] = vertices[face[j]]
your_mesh.save("output.stl")
```

### stl_tools (One-liner conversion)
- **License**: MIT
- **Features**: numpy array → STL in one function call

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

### Open3D (Point cloud workflows)
- **License**: MIT
- **Features**: Point cloud → mesh, Poisson reconstruction, depth image processing

```bash
pip install open3d
```
```python
import open3d as o3d
import numpy as np

# Depth image → point cloud → mesh
depth = o3d.geometry.Image(depth_array.astype(np.float32))
intrinsic = o3d.camera.PinholeCameraIntrinsic(
    width, height, fx=500, fy=500, cx=width/2, cy=height/2
)
pcd = o3d.geometry.PointCloud.create_from_depth_image(depth, intrinsic)
pcd.estimate_normals()
mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
o3d.io.write_triangle_mesh("output.stl", mesh)
```

---

## 3D Modeling Software

### OpenSCAD (Programmatic, heightmap native)
- **License**: GPLv2+
- **Platform**: All OS
- **Key feature**: `surface()` command reads PNG as heightmap

```scad
// heightmap_to_3d.scad
scale([0.1, 0.1, 0.05])
  surface(file = "depth.png", center = true);
```
```bash
openscad -o output.stl heightmap_to_3d.scad
```

### Blender (Python API)
- **License**: GPLv2+
- **Key feature**: Full 3D suite, scriptable with bpy

```bash
# Run headless:
blender --background --python my_script.py
```

### MeshLab / PyMeshLab (Mesh processing)
- **License**: GPLv3
- **Key feature**: Repair, decimate, Poisson reconstruction

```bash
pip install pymeshlab
```
```python
import pymeshlab
ms = pymeshlab.MeshSet()
ms.load_new_mesh("input.stl")
ms.meshing_repair_non_manifold_edges()
ms.meshing_close_holes(maxholesize=100)
ms.meshing_decimation_quadric_edge_collapse(targetfacenum=100000)
ms.save_current_mesh("output_clean.stl")
```

---

## Photogrammetry

### COLMAP (Gold standard)
- **License**: BSD-3
- **Platform**: All OS (binaries + pip install pycolmap)

```bash
# Full automatic pipeline:
colmap automatic_reconstructor \
    --workspace_path ./workspace \
    --image_path ./images

# Or step-by-step:
colmap feature_extractor --database_path db.db --image_path ./images
colmap exhaustive_matcher --database_path db.db
colmap mapper --database_path db.db --image_path ./images --output_path ./sparse
colmap image_undistorter --image_path ./images --input_path ./sparse/0 --output_path ./dense
colmap patch_match_stereo --workspace_path ./dense
colmap stereo_fusion --workspace_path ./dense --output_path fused.ply
colmap poisson_mesher --input_path fused.ply --output_path mesh.ply
```

### Meshroom (GUI-based, free)
- **License**: MPL-2.0
- **Platform**: Windows/Linux (CUDA required)
- **Usage**: Drag photos in → click Start → export mesh

### OpenMVS (Dense reconstruction)
- **License**: AGPL-3.0
- **Usage**: Follows COLMAP sparse reconstruction

```bash
InterfaceCOLMAP -i ./sparse -o scene.mvs
DensifyPointCloud scene.mvs
ReconstructMesh scene_dense.mvs
RefineMesh scene_dense_mesh.mvs
TextureMesh scene_dense_mesh_refine.mvs
```

---

## End-to-End Solutions

### InstantMesh (Single image → mesh in 10s)
- **Source**: https://github.com/TencentARC/InstantMesh
- **License**: Apache 2.0
- **Method**: Multiview diffusion + LRM sparse-view reconstruction

```bash
git clone https://github.com/TencentARC/InstantMesh && cd InstantMesh
pip install -r requirements.txt
python run.py configs/instant-mesh-large.yaml input.png --export_mesh
```

### Web Tools (No Code)

| Tool | URL | Type |
|------|-----|------|
| 3DP Rocks | https://3dp.rocks/lithophane/ | Lithophane generator |
| ItsLitho | https://itslitho.com | Advanced lithophane |
| imagetostl.com | https://imagetostl.com | Height map → STL |
| lithophanemaker.com | https://lithophanemaker.com | Lithophane |

---

## Utility Libraries

| Library | Purpose | Install |
|---------|---------|---------|
| Pillow | Image loading/manipulation | `pip install pillow` |
| OpenCV | Image processing, edge detection | `pip install opencv-python` |
| scipy | Gaussian filtering, interpolation | `pip install scipy` |
| scikit-image | Advanced image processing | `pip install scikit-image` |
| potrace | Bitmap → vector tracing | `brew install potrace` |
| ImageMagick | Image conversion | `brew install imagemagick` |
