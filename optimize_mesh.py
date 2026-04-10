#!/opt/homebrew/bin/python3.12
"""
3D Mesh Optimization Pipeline — No Blender Required
=====================================================
Source of truth: USDZ file (mesh + UV + texture are all correct and aligned).
The OBJ export has a DIFFERENT UV layout and cannot be used with the USDZ texture.

Pipeline:
  Step 1  Load high-poly mesh + UV + textures directly from USDZ (via pxr/OpenUSD)
  Step 2  Decimate mesh  (pymeshlab Quadric Edge Collapse — ~88 % face reduction)
  Step 3  UV Unwrap      (xatlas — equivalent to Blender "Smart UV Project", margin 0.02)
  Step 4  Shrinkwrap     (snap low-poly vertices onto the high-poly surface)
  Step 5  Bake diffuse   (transfer colour from high-poly UV space → new UV space)
  Step 6  Bake normal    (transfer normal detail from high-poly → new UV space)
  Step 7  Export         optimized.obj + optimized.mtl + optimized_diffuse.png
                         + optimized_normal.png + optimized.glb

Usage:
  python3.12 optimize_mesh.py               # defaults below
  python3.12 optimize_mesh.py --faces 3000  # custom face target
  python3.12 optimize_mesh.py --faces 5000 --texsize 4096
"""

import os
import sys
import zipfile
import tempfile
import argparse
import time
import shutil
import numpy as np
import trimesh
import xatlas
import pymeshlab
from PIL import Image
from scipy.ndimage import binary_dilation, convolve

# ─────────────────────────────── Configuration ────────────────────────────────
INPUT_USDZ        = "/Users/radhikarungta/Documents/3D MESH OPTIMIZATION 2 /original.usdz"
OUTPUT_DIR        = "/Users/radhikarungta/Documents/3D MESH OPTIMIZATION 2 /output"

TARGET_FACE_COUNT = 3000    # polygon target (88 % reduction from 25 k)
TEXTURE_SIZE      = 2048    # baked texture resolution (pixels)
SMOOTH_ITERATIONS = 3       # HC-Laplacian smooth passes after decimation
ISLAND_MARGIN     = 0.02    # xatlas chart padding  (matches Blender default 0.02)
BAKE_BATCH_SIZE   = 60_000  # texel queries per closest-point batch
SEAM_FILL_ITERS   = 6       # dilation passes to fill UV-seam gaps


# ─────────────────────────────── Logging ──────────────────────────────────────
def log(msg: str, indent: int = 0):
    prefix = "  " * indent
    print(f"[{time.strftime('%H:%M:%S')}]{prefix} {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load mesh + UV + textures from USDZ
# ═══════════════════════════════════════════════════════════════════════════════
def load_usdz(usdz_path: str):
    """
    Extract everything needed from the USDZ archive:
      • hp_verts    (V, 3)    float32  — 3-D vertex positions
      • hp_faces    (F, 3)    int32    — vertex indices per face
      • hp_uvs      (U, 2)    float32  — unique UV coordinates
      • hp_face_uvs (F, 3)    int32    — UV index per face-vertex
      • diffuse_img           PIL Image  (RGB)
      • normal_img            PIL Image  (RGB) or None
      • ao_img                PIL Image  (RGB) or None

    Why USDZ and not OBJ?
    The OBJ export has a completely different UV layout from the USDZ texture.
    The USDZ was created by Apple RealityKit Object Capture which bakes mesh
    + UV + textures together as a consistent set.
    """
    log("STEP 1 — Loading USDZ mesh + UV + textures")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Extract archive ───────────────────────────────────────────────────
    extract_dir = os.path.join(OUTPUT_DIR, "_usdz_extracted")
    os.makedirs(extract_dir, exist_ok=True)

    with zipfile.ZipFile(usdz_path, "r") as z:
        z.extractall(extract_dir)
        names = z.namelist()

    usdc_path = next(
        os.path.join(extract_dir, n) for n in names if n.endswith(".usdc")
    )
    log(f"  USDC: {os.path.basename(usdc_path)}", indent=1)

    # ── Read mesh via pxr ─────────────────────────────────────────────────
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usdc_path)
    hp_verts = hp_faces = hp_uvs = hp_face_uvs = None

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh  = UsdGeom.Mesh(prim)
        pts   = np.array(mesh.GetPointsAttr().Get(),            dtype=np.float32)
        fc    = np.array(mesh.GetFaceVertexCountsAttr().Get(),  dtype=np.int32)
        fi    = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)

        if not np.all(fc == 3):
            # Triangulate quads / polygons if needed
            log("  WARNING: Non-triangle faces found; triangulating...", indent=1)
            new_fi = []
            pos = 0
            for n in fc:
                verts_in_face = fi[pos:pos+n]
                for k in range(1, n-1):
                    new_fi.extend([verts_in_face[0], verts_in_face[k], verts_in_face[k+1]])
                pos += n
            fi = np.array(new_fi, dtype=np.int32)
            total_tris = len(fi) // 3
        else:
            total_tris = len(fc)

        hp_verts = pts
        hp_faces = fi.reshape(-1, 3)

        # ── UV primvar ──────────────────────────────────────────────────────
        pvars   = UsdGeom.PrimvarsAPI(prim)
        uv_pv   = pvars.GetPrimvar("primvars:st")
        uv_vals = np.array(uv_pv.Get(),        dtype=np.float32)
        uv_idx  = np.array(uv_pv.GetIndices(), dtype=np.int32)
        hp_uvs      = uv_vals
        hp_face_uvs = uv_idx.reshape(-1, 3)

        log(f"  Vertices:   {len(hp_verts):,}", indent=1)
        log(f"  Faces:      {len(hp_faces):,}", indent=1)
        log(f"  UV coords:  {len(hp_uvs):,}  (faceVarying, indexed)", indent=1)
        break

    if hp_verts is None:
        raise RuntimeError("No UsdGeom.Mesh found in USDC")

    # ── Load textures ─────────────────────────────────────────────────────
    def _find_tex(keyword):
        for root, _, files in os.walk(extract_dir):
            for f in files:
                if keyword in f and f.endswith(".png"):
                    return os.path.join(root, f)
        return None

    diffuse_path = _find_tex("_tex0")
    normal_path  = _find_tex("_norm0")
    ao_path      = _find_tex("_ao0")

    diffuse_img = Image.open(diffuse_path).convert("RGB") if diffuse_path else None
    normal_img  = Image.open(normal_path).convert("RGB")  if normal_path  else None
    ao_img      = Image.open(ao_path).convert("RGB")      if ao_path      else None

    if diffuse_img:
        log(f"  Diffuse:    {diffuse_img.size[0]}×{diffuse_img.size[1]}  ({diffuse_path})", indent=1)
        # Save a copy so user can see the source
        diffuse_img.save(os.path.join(OUTPUT_DIR, "source_diffuse.png"))
    if normal_img:
        log(f"  Normal:     {normal_img.size}", indent=1)
    if ao_img:
        log(f"  AO:         {ao_img.size}", indent=1)

    return hp_verts, hp_faces, hp_uvs, hp_face_uvs, diffuse_img, normal_img, ao_img


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Decimate + Smooth
# ═══════════════════════════════════════════════════════════════════════════════
def decimate_and_smooth(verts: np.ndarray, faces: np.ndarray,
                        target_faces: int, smooth_iters: int):
    """
    Quadric Edge Collapse decimation + HC-Laplacian smoothing.
    USDZ mesh already has proper shared-vertex topology — no welding needed.
    """
    log(f"STEP 2 — Decimating {len(faces):,} → {target_faces:,} faces  +  smoothing")

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(
        vertex_matrix=verts.astype(np.float64),
        face_matrix=faces,
    ))

    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=target_faces,
        qualitythr=0.3,
        preserveboundary=True,
        preservenormal=True,
        optimalplacement=True,
        planarquadric=False,
    )
    log(f"  After decimate: {ms.current_mesh().face_number()} faces", indent=1)

    # HC-Laplacian: better volume-preservation than plain Laplacian
    for _ in range(smooth_iters):
        ms.apply_coord_hc_laplacian_smoothing()
    log(f"  Applied {smooth_iters}× HC-Laplacian smoothing", indent=1)

    m = ms.current_mesh()
    lp_verts = m.vertex_matrix().astype(np.float32)
    lp_faces = m.face_matrix().astype(np.int32)
    log(f"  Low-poly: {len(lp_verts):,} verts, {len(lp_faces):,} faces", indent=1)
    return lp_verts, lp_faces


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — UV Unwrap with xatlas
# ═══════════════════════════════════════════════════════════════════════════════
def uvunwrap_xatlas(verts: np.ndarray, faces: np.ndarray,
                    island_margin: float = 0.02):
    """
    xatlas UV unwrap — equivalent to Blender "Smart UV Project" (margin 0.02).
    Creates a non-overlapping UV atlas in [0,1]².
    """
    log(f"STEP 3 — UV unwrapping with xatlas (island_margin={island_margin})")

    atlas = xatlas.Atlas()
    atlas.add_mesh(verts.astype(np.float32), faces.astype(np.uint32))

    chart_opts = xatlas.ChartOptions()
    chart_opts.max_iterations = 4

    pack_opts = xatlas.PackOptions()
    pack_opts.padding = max(1, int(island_margin * 512))
    pack_opts.texels_per_unit = 0   # auto

    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)

    vmapping, new_indices, new_uvs = atlas[0]
    new_verts = verts[vmapping]

    log(f"  Verts after seam splits: {len(new_verts):,}", indent=1)
    log(f"  UV U=[{new_uvs[:,0].min():.3f},{new_uvs[:,0].max():.3f}]  "
        f"V=[{new_uvs[:,1].min():.3f},{new_uvs[:,1].max():.3f}]", indent=1)

    return (new_verts.astype(np.float32),
            new_indices.astype(np.int32),
            new_uvs.astype(np.float32),
            vmapping)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Shrinkwrap
# ═══════════════════════════════════════════════════════════════════════════════
def shrinkwrap(lp_verts: np.ndarray,
               hp_verts: np.ndarray, hp_faces: np.ndarray) -> np.ndarray:
    """
    Snap every low-poly vertex to the closest point on the high-poly surface
    (Blender Shrinkwrap — Nearest Surface Point mode).
    """
    log("STEP 4 — Shrinkwrap (snap low-poly → high-poly surface)")
    hp_mesh = trimesh.Trimesh(vertices=hp_verts, faces=hp_faces, process=False)
    closest, distances, _ = trimesh.proximity.closest_point(hp_mesh, lp_verts)
    log(f"  Avg snap dist: {distances.mean():.6f}  Max: {distances.max():.6f}", indent=1)
    return closest.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 & 6 — Texture Baking  (diffuse + normal map)
# ═══════════════════════════════════════════════════════════════════════════════

def _bary_2d(px, py, x0, y0, x1, y1, x2, y2):
    """Vectorised 2-D barycentric coordinates."""
    denom = (y1 - y2)*(x0 - x2) + (x2 - x1)*(y0 - y2)
    if abs(denom) < 1e-10:
        return None
    w0 = ((y1 - y2)*(px - x2) + (x2 - x1)*(py - y2)) / denom
    w1 = ((y2 - y0)*(px - x2) + (x0 - x2)*(py - y2)) / denom
    w2 = 1.0 - w0 - w1
    return w0, w1, w2


def _sample_texture(pts_3d, face_ids,
                    hp_verts, hp_faces, hp_face_uv_arr, tex_arr):
    """
    For each 3-D point (on the high-poly surface), compute its UV via
    barycentric interpolation then sample the texture with bilinear filtering.

    UV V-axis convention:
      USDZ (Apple RealityKit) uses OpenGL convention — V=0 at BOTTOM of image.
      PNG image row-0 is the TOP, so we flip V: image_row = (1 - V) * (H-1).
    """
    H, W = tex_arr.shape[:2]

    f_verts = hp_verts[hp_faces[face_ids]]   # (N, 3, 3)
    f_uvs   = hp_face_uv_arr[face_ids]       # (N, 3, 2)

    v0, v1, v2 = f_verts[:,0], f_verts[:,1], f_verts[:,2]
    e0, e1, e2 = v1 - v0, v2 - v0, pts_3d - v0

    d00 = np.einsum("ij,ij->i", e0, e0)
    d01 = np.einsum("ij,ij->i", e0, e1)
    d11 = np.einsum("ij,ij->i", e1, e1)
    d20 = np.einsum("ij,ij->i", e2, e0)
    d21 = np.einsum("ij,ij->i", e2, e1)
    denom = d00*d11 - d01*d01
    safe  = np.abs(denom) > 1e-12

    w1 = np.where(safe, (d11*d20 - d01*d21) / np.where(safe, denom, 1.0), 0.0)
    w2 = np.where(safe, (d00*d21 - d01*d20) / np.where(safe, denom, 1.0), 0.0)
    w0 = 1.0 - w1 - w2
    w0 = np.clip(w0, 0, 1); w1 = np.clip(w1, 0, 1); w2 = np.clip(w2, 0, 1)
    ws = np.maximum(w0 + w1 + w2, 1e-6)
    w0 /= ws;  w1 /= ws;  w2 /= ws

    uv = w0[:,None]*f_uvs[:,0] + w1[:,None]*f_uvs[:,1] + w2[:,None]*f_uvs[:,2]

    # Bilinear sample — V flipped (OpenGL → image convention)
    tx = np.clip(uv[:,0] * (W-1), 0, W-1)
    ty = np.clip((1.0 - uv[:,1]) * (H-1), 0, H-1)
    tx0 = np.floor(tx).astype(np.int32);  tx1 = np.minimum(tx0+1, W-1)
    ty0 = np.floor(ty).astype(np.int32);  ty1 = np.minimum(ty0+1, H-1)
    fx = (tx - tx0)[:,None];  fy = (ty - ty0)[:,None]

    return (tex_arr[ty0,tx0]*(1-fx)*(1-fy) + tex_arr[ty0,tx1]*fx*(1-fy) +
            tex_arr[ty1,tx0]*(1-fx)*fy    + tex_arr[ty1,tx1]*fx*fy)


def _fill_seams(output, coverage, iterations=6):
    """Dilate covered pixels outward to prevent black UV-seam borders."""
    result = output.copy()
    mask   = coverage.astype(bool)
    kern   = np.ones((3, 3), dtype=np.float32)
    for _ in range(iterations):
        if np.all(mask):
            break
        new_mask  = binary_dilation(mask)
        new_px    = new_mask & ~mask
        if not np.any(new_px):
            break
        for c in range(result.shape[2]):
            chan  = result[:,:,c] * mask
            csum  = convolve(chan,              kern, mode="constant", cval=0.0)
            cnt   = convolve(mask.astype("f4"), kern, mode="constant", cval=0.0)
            avg   = np.where(cnt > 0, csum / np.maximum(cnt, 1e-6), 0.0)
            result[:,:,c] = np.where(new_px, avg, result[:,:,c])
        mask = new_mask
    return result


def _rasterise_and_bake(lp_verts, lp_faces, lp_uvs,
                         hp_verts, hp_faces, hp_face_uv_arr,
                         source_img, output_size, batch_size, label="diffuse"):
    """
    Core baking routine — rasterises low-poly UV space, finds each texel's
    3-D position, queries the closest point on the high-poly mesh, and
    samples the source image.
    """
    if source_img is None:
        return None

    log(f"  Baking {label} ({output_size}×{output_size})...", indent=1)
    tex_arr  = np.array(source_img.convert("RGB"), dtype=np.float32) / 255.0
    H = W    = output_size
    output   = np.zeros((H, W, 3), dtype=np.float32)
    coverage = np.zeros((H, W),    dtype=bool)

    hp_mesh  = trimesh.Trimesh(vertices=hp_verts, faces=hp_faces, process=False)

    # ── Rasterise all low-poly UV triangles → list of (3D pt, pixel) ──────
    all_pts, all_pix = [], []
    for fi in range(len(lp_faces)):
        vi0, vi1, vi2 = lp_faces[fi]
        p0, p1, p2   = lp_verts[vi0], lp_verts[vi1], lp_verts[vi2]
        u0, u1, u2   = lp_uvs[vi0],   lp_uvs[vi1],   lp_uvs[vi2]

        x0, y0 = u0[0]*(W-1), (1-u0[1])*(H-1)
        x1, y1 = u1[0]*(W-1), (1-u1[1])*(H-1)
        x2, y2 = u2[0]*(W-1), (1-u2[1])*(H-1)

        xmin = max(0,   int(np.floor(min(x0,x1,x2))))
        xmax = min(W-1, int(np.ceil (max(x0,x1,x2))))
        ymin = max(0,   int(np.floor(min(y0,y1,y2))))
        ymax = min(H-1, int(np.ceil (max(y0,y1,y2))))
        if xmax < xmin or ymax < ymin:
            continue

        xs = np.arange(xmin, xmax+1, dtype=np.float32)
        ys = np.arange(ymin, ymax+1, dtype=np.float32)
        px, py = np.meshgrid(xs, ys)
        px = px.ravel();  py = py.ravel()

        bary = _bary_2d(px, py, x0,y0, x1,y1, x2,y2)
        if bary is None:
            continue
        w0, w1, w2 = bary
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        w0i, w1i, w2i = w0[inside], w1[inside], w2[inside]
        pxi = px[inside].astype(np.int32)
        pyi = py[inside].astype(np.int32)
        pts = w0i[:,None]*p0 + w1i[:,None]*p1 + w2i[:,None]*p2

        all_pts.append(pts.astype(np.float32))
        all_pix.append(np.stack([pxi, pyi], axis=1))

    if not all_pts:
        log("  WARNING: No texels rasterised!", indent=2)
        return Image.fromarray((output*255).astype(np.uint8))

    all_pts = np.concatenate(all_pts, axis=0)
    all_pix = np.concatenate(all_pix, axis=0)
    log(f"    Texels: {len(all_pts):,}", indent=2)

    # ── Batch closest-point + texture sample ──────────────────────────────
    all_colors = np.zeros((len(all_pts), 3), dtype=np.float32)
    n_batches  = (len(all_pts) + batch_size - 1) // batch_size
    for bi in range(n_batches):
        s = bi * batch_size
        e = min(s + batch_size, len(all_pts))
        closest, _, face_ids = trimesh.proximity.closest_point(hp_mesh, all_pts[s:e])
        all_colors[s:e] = _sample_texture(
            closest, face_ids, hp_verts, hp_faces, hp_face_uv_arr, tex_arr)
        if bi % 5 == 0 or bi == n_batches-1:
            log(f"    {e:,}/{len(all_pts):,} texels ({100*e//len(all_pts)}%)", indent=3)

    px_x = all_pix[:,0];  px_y = all_pix[:,1]
    valid = (px_x >= 0) & (px_x < W) & (px_y >= 0) & (px_y < H)
    output[px_y[valid], px_x[valid]]   = all_colors[valid]
    coverage[px_y[valid], px_x[valid]] = True

    log(f"    UV coverage: {100*coverage.sum()/(H*W):.1f}%", indent=2)
    log(f"    Filling seams...", indent=2)
    output = _fill_seams(output, coverage, iterations=SEAM_FILL_ITERS)

    return Image.fromarray((np.clip(output, 0, 1)*255).astype(np.uint8))


def bake_textures(lp_verts, lp_faces, lp_uvs,
                  hp_verts, hp_faces, hp_uvs, hp_face_uvs,
                  diffuse_img, normal_img,
                  output_size=2048, batch_size=60_000):
    """Bake diffuse + normal map from high-poly UV space to new low-poly UV."""
    log("STEP 5 — Baking textures")

    hp_face_uv_arr = hp_uvs[hp_face_uvs]   # (F, 3, 2) — indexed UV per face

    diffuse_baked = _rasterise_and_bake(
        lp_verts, lp_faces, lp_uvs,
        hp_verts, hp_faces, hp_face_uv_arr,
        diffuse_img, output_size, batch_size, label="diffuse")

    normal_baked = _rasterise_and_bake(
        lp_verts, lp_faces, lp_uvs,
        hp_verts, hp_faces, hp_face_uv_arr,
        normal_img, output_size, batch_size, label="normal map")

    return diffuse_baked, normal_baked


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — Export
# ═══════════════════════════════════════════════════════════════════════════════
def _vertex_normals(verts, faces):
    norms = np.zeros_like(verts)
    face_n = np.cross(verts[faces[:,1]]-verts[faces[:,0]],
                      verts[faces[:,2]]-verts[faces[:,0]])
    for i in range(3):
        np.add.at(norms, faces[:,i], face_n)
    mag = np.linalg.norm(norms, axis=1, keepdims=True)
    norms /= np.where(mag > 0, mag, 1.0)
    return norms.astype(np.float32)


def export_obj(verts, faces, uvs, diffuse_path, normal_path,
               out_dir, name="optimized"):
    """Save OBJ + MTL + textures."""
    os.makedirs(out_dir, exist_ok=True)
    obj_path = os.path.join(out_dir, f"{name}.obj")
    mtl_path = os.path.join(out_dir, f"{name}.mtl")

    normals = _vertex_normals(verts, faces)

    # MTL
    with open(mtl_path, "w") as f:
        f.write(f"newmtl Material\n"
                f"Ka 1.000 1.000 1.000\n"
                f"Kd 1.000 1.000 1.000\n"
                f"Ks 0.000 0.000 0.000\n"
                f"Ns 10.0\nillum 2\n"
                f"map_Kd {name}_diffuse.png\n")
        if normal_path:
            f.write(f"map_bump {name}_normal.png\n"
                    f"norm {name}_normal.png\n")

    # OBJ
    with open(obj_path, "w") as f:
        f.write(f"# Optimized mesh — 3D Mesh Optimization Pipeline\n"
                f"mtllib {name}.mtl\no OptimizedMesh\n\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        f.write("\n")
        for uv in uvs:
            f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
        f.write("\n")
        for n in normals:
            f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
        f.write("\nusemtl Material\n")
        for face in faces:
            i0, i1, i2 = face[0]+1, face[1]+1, face[2]+1
            f.write(f"f {i0}/{i0}/{i0} {i1}/{i1}/{i1} {i2}/{i2}/{i2}\n")

    log(f"  OBJ: {obj_path}", indent=1)
    return obj_path


def export_glb(verts, faces, uvs, diffuse_img, normal_img, out_dir, name="optimized"):
    """Save binary GLTF (.glb)."""
    glb_path = os.path.join(out_dir, f"{name}.glb")
    try:
        pbr = trimesh.visual.material.PBRMaterial(
            baseColorTexture=diffuse_img,
            normalTexture=normal_img,
            roughnessFactor=0.9,
        )
        visual = trimesh.visual.TextureVisuals(uv=uvs, material=pbr)
        mesh   = trimesh.Trimesh(vertices=verts, faces=faces,
                                  visual=visual, process=False)
        mesh.export(glb_path)
        log(f"  GLB: {glb_path}", indent=1)
    except Exception as exc:
        # Fallback: simple material
        try:
            mat    = trimesh.visual.texture.SimpleMaterial(image=diffuse_img)
            visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
            mesh   = trimesh.Trimesh(vertices=verts, faces=faces,
                                      visual=visual, process=False)
            mesh.export(glb_path)
            log(f"  GLB (simple material): {glb_path}", indent=1)
        except Exception as exc2:
            log(f"  GLB export skipped: {exc2}", indent=1)
    return glb_path


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="3D Mesh Optimization Pipeline")
    parser.add_argument("--faces",   type=int, default=TARGET_FACE_COUNT)
    parser.add_argument("--texsize", type=int, default=TEXTURE_SIZE)
    parser.add_argument("--smooth",  type=int, default=SMOOTH_ITERATIONS)
    args = parser.parse_args()

    t0 = time.time()
    log("=" * 60)
    log("3D MESH OPTIMIZATION PIPELINE")
    log("=" * 60)
    log(f"Source USDZ : {INPUT_USDZ}")
    log(f"Output dir  : {OUTPUT_DIR}")
    log(f"Target faces: {args.faces}   Texture: {args.texsize}px")
    log("")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1 — Load USDZ
    (hp_verts, hp_faces, hp_uvs, hp_face_uvs,
     diffuse_img, normal_img, ao_img) = load_usdz(INPUT_USDZ)

    # Step 2 — Decimate + Smooth
    lp_verts, lp_faces = decimate_and_smooth(
        hp_verts, hp_faces, args.faces, args.smooth)

    # Step 3 — UV Unwrap
    lp_verts_uv, lp_faces_new, lp_uvs, _ = uvunwrap_xatlas(
        lp_verts, lp_faces, ISLAND_MARGIN)

    # Step 4 — Shrinkwrap
    lp_verts_final = shrinkwrap(lp_verts_uv, hp_verts, hp_faces)

    # Step 5+6 — Bake diffuse + normal
    diffuse_baked, normal_baked = bake_textures(
        lp_verts_final, lp_faces_new, lp_uvs,
        hp_verts, hp_faces, hp_uvs, hp_face_uvs,
        diffuse_img, normal_img,
        output_size=args.texsize,
        batch_size=BAKE_BATCH_SIZE,
    )

    # Save baked textures
    diffuse_out_path = os.path.join(OUTPUT_DIR, "optimized_diffuse.png")
    normal_out_path  = None
    diffuse_baked.save(diffuse_out_path)
    log(f"  Diffuse saved: {diffuse_out_path}", indent=1)
    if normal_baked:
        normal_out_path = os.path.join(OUTPUT_DIR, "optimized_normal.png")
        normal_baked.save(normal_out_path)
        log(f"  Normal saved:  {normal_out_path}", indent=1)

    # Step 7 — Export
    log("STEP 6 — Exporting")
    export_obj(lp_verts_final, lp_faces_new, lp_uvs,
               diffuse_out_path, normal_out_path, OUTPUT_DIR)
    export_glb(lp_verts_final, lp_faces_new, lp_uvs,
               diffuse_baked, normal_baked, OUTPUT_DIR)

    elapsed = time.time() - t0
    log("")
    log("=" * 60)
    log(f"DONE in {elapsed:.1f}s  —  output: {OUTPUT_DIR}")
    log("Files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.startswith("_"):
            continue
        fp = os.path.join(OUTPUT_DIR, f)
        if os.path.isfile(fp):
            log(f"  {f}  ({os.path.getsize(fp)//1024} KB)", indent=1)
    log("=" * 60)


if __name__ == "__main__":
    main()
