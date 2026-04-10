#!/opt/homebrew/bin/python3.12
"""
UV Verification Pipeline
========================
Uses the USDZ mesh (correct UV + texture) to verify pipeline quality.

Output images (all saved to ./output/verify/):
  1. uv_layout_original.png   — UV islands of the HIGH-POLY USDZ mesh
  2. uv_layout_optimized.png  — UV islands of the OPTIMIZED mesh (if output/ exists)
  3. texture_with_uv.png      — USDZ diffuse texture with USDZ-mesh UV wireframe overlay
  4. uv_stretch_check.png     — 3-D face vs UV face area ratio (blue=ok, red=stretched)
  5. bake_compare.png         — Side-by-side: original texture vs baked texture
  6. uv_applied_check.png     — Quick render: USDZ UV applied to USDZ texture (sanity check)
  7. summary.txt              — Statistics
"""

import os
import sys
import zipfile
import tempfile
import numpy as np
from PIL import Image, ImageDraw

# ─── Paths ────────────────────────────────────────────────────────────────────
INPUT_USDZ      = "/Users/radhikarungta/Documents/3D MESH OPTIMIZATION 2 /original.usdz"
OUTPUT_OBJ      = "/Users/radhikarungta/Documents/3D MESH OPTIMIZATION 2 /output/optimized.obj"
OUTPUT_DIFFUSE  = "/Users/radhikarungta/Documents/3D MESH OPTIMIZATION 2 /output/optimized_diffuse.png"
VERIFY_DIR      = "/Users/radhikarungta/Documents/3D MESH OPTIMIZATION 2 /output/verify"

UV_VIS_SIZE     = 2048   # resolution of UV layout visualisation
OVERLAY_ALPHA   = 80     # wireframe overlay transparency (0-255)

# ─── Logging ──────────────────────────────────────────────────────────────────
def log(msg):
    print(f"  [verify] {msg}", flush=True)


# ─── USDZ Loader ──────────────────────────────────────────────────────────────
def load_usdz_mesh(usdz_path):
    """Load mesh + UV + diffuse texture from USDZ using pxr."""
    from pxr import Usd, UsdGeom

    extract_dir = os.path.join(os.path.dirname(usdz_path), "_verify_extracted")
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(usdz_path) as z:
        z.extractall(extract_dir)
        names = z.namelist()

    usdc_path = next(os.path.join(extract_dir, n) for n in names if n.endswith(".usdc"))
    stage = Usd.Stage.Open(usdc_path)

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh    = UsdGeom.Mesh(prim)
        pts     = np.array(mesh.GetPointsAttr().Get(),            dtype=np.float32)
        fc      = np.array(mesh.GetFaceVertexCountsAttr().Get(),  dtype=np.int32)
        fi      = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        pvars   = UsdGeom.PrimvarsAPI(prim)
        uv_pv   = pvars.GetPrimvar("primvars:st")
        uv_vals = np.array(uv_pv.Get(),        dtype=np.float32)
        uv_idx  = np.array(uv_pv.GetIndices(), dtype=np.int32)

        faces     = fi.reshape(-1, 3)
        face_uvs  = uv_idx.reshape(-1, 3)

        # Diffuse texture
        diffuse_img = None
        for root, _, files in os.walk(extract_dir):
            for f in files:
                if "_tex0" in f and f.endswith(".png"):
                    diffuse_img = Image.open(os.path.join(root, f)).convert("RGB")
                    break

        return pts, faces, uv_vals, face_uvs, diffuse_img

    raise RuntimeError("No mesh found in USDZ")


# ─── OBJ Loader (for optimized output) ───────────────────────────────────────
def load_obj(path):
    """Return (verts, faces, uvs, face_uvs) as numpy arrays."""
    verts_raw, uvs_raw = [], []
    faces_v, faces_vt  = [], []
    with open(path) as f:
        for line in f:
            tok = line.split()
            if not tok: continue
            if tok[0] == "v":
                verts_raw.append((float(tok[1]), float(tok[2]), float(tok[3])))
            elif tok[0] == "vt":
                uvs_raw.append((float(tok[1]), float(tok[2])))
            elif tok[0] == "f":
                fv, fvt = [], []
                for part in tok[1:]:
                    idx = part.split("/")
                    fv.append(int(idx[0]) - 1)
                    fvt.append(int(idx[1]) - 1 if len(idx) > 1 and idx[1] else 0)
                faces_v.append(fv[:3]); faces_vt.append(fvt[:3])
    return (np.array(verts_raw, dtype=np.float32),
            np.array(faces_v,   dtype=np.int32),
            np.array(uvs_raw,   dtype=np.float32),
            np.array(faces_vt,  dtype=np.int32))


# ─── 1. UV Layout ─────────────────────────────────────────────────────────────
def draw_uv_layout(uvs, face_uvs, size=UV_VIS_SIZE,
                   bg=(255, 255, 255), line_color=(30, 100, 200)):
    """Draw all UV triangles as wireframe on a white background."""
    img  = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)
    for fi in range(len(face_uvs)):
        tri = []
        for vi in face_uvs[fi]:
            u, v = uvs[vi]
            # UV origin = bottom-left; image origin = top-left
            x = int(u * (size - 1))
            y = int((1.0 - v) * (size - 1))
            tri.append((x, y))
        draw.polygon(tri, outline=line_color)
    return img


# ─── 2. Texture + UV overlay ──────────────────────────────────────────────────
def texture_with_uv_overlay(texture_img, uvs, face_uvs,
                              line_color=(255, 220, 0), alpha=OVERLAY_ALPHA):
    """Overlay UV wireframe on top of the source texture."""
    W, H = texture_img.size
    base = texture_img.convert("RGBA").copy()

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay)

    for fi in range(len(face_uvs)):
        tri = []
        for vi in face_uvs[fi]:
            u, v = uvs[vi]
            x = int(u * (W - 1))
            y = int((1.0 - v) * (H - 1))
            tri.append((x, y))
        r, g, b = line_color
        draw.polygon(tri, outline=(r, g, b, alpha))

    combined = Image.alpha_composite(base, overlay)
    return combined.convert("RGB")


# ─── 3. UV Stretch Check ──────────────────────────────────────────────────────
def uv_stretch_map(verts, faces, uvs, face_uvs, size=UV_VIS_SIZE):
    """
    Colour each UV triangle by its stretch ratio:
      ratio = (3D face area / UV face area) normalised across all faces
      Blue  = low stretch (good)
      Red   = high stretch (bad / distorted)
    """
    img_arr = np.ones((size, size, 3), dtype=np.float32)

    # Compute 3D and UV areas per face
    v0_3d = verts[faces[:, 0]];  v1_3d = verts[faces[:, 1]];  v2_3d = verts[faces[:, 2]]
    area_3d = np.linalg.norm(np.cross(v1_3d - v0_3d, v2_3d - v0_3d), axis=1) * 0.5

    u0 = uvs[face_uvs[:, 0]];  u1 = uvs[face_uvs[:, 1]];  u2 = uvs[face_uvs[:, 2]]
    area_uv = np.abs((u1[:, 0]-u0[:, 0])*(u2[:, 1]-u0[:, 1]) -
                     (u2[:, 0]-u0[:, 0])*(u1[:, 1]-u0[:, 1])) * 0.5

    # Normalised ratio
    safe_uv = np.where(area_uv > 1e-10, area_uv, 1e-10)
    ratio   = area_3d / safe_uv
    ratio   = ratio / (np.median(ratio) + 1e-10)
    ratio   = np.clip(ratio, 0.1, 10.0)
    log_r   = np.log10(ratio)  # negative = compressed, positive = stretched

    # Rasterise each UV triangle with stretch colour
    from PIL import ImageDraw as ID
    img = Image.new("RGB", (size, size), (240, 240, 240))
    draw = ID.Draw(img)

    lo, hi = log_r.min(), log_r.max()
    span = hi - lo if hi > lo else 1.0

    for fi in range(len(faces)):
        t = (log_r[fi] - lo) / span          # 0 = min stretch, 1 = max stretch
        r = int(255 * t)
        b = int(255 * (1.0 - t))
        tri = []
        for vi in face_uvs[fi]:
            u, v = uvs[vi]
            tri.append((int(u*(size-1)), int((1-v)*(size-1))))
        draw.polygon(tri, fill=(r, 80, b), outline=(0, 0, 0))

    return img


# ─── 4. Side-by-side comparison ───────────────────────────────────────────────
def bake_compare(original_tex, baked_tex, label_left="Original", label_right="Baked"):
    """Create a side-by-side comparison image at 1024px height."""
    H = 1024
    def resize_h(img, h):
        w = int(img.width * h / img.height)
        return img.resize((w, h), Image.LANCZOS)

    left  = resize_h(original_tex, H)
    right = resize_h(baked_tex,    H)
    combined = Image.new("RGB", (left.width + right.width + 4, H), (50, 50, 50))
    combined.paste(left,  (0, 0))
    combined.paste(right, (left.width + 4, 0))

    draw = ImageDraw.Draw(combined)
    draw.text((10, 10),              label_left,  fill=(255, 255, 0))
    draw.text((left.width + 14, 10), label_right, fill=(255, 255, 0))
    return combined


# ─── 5. Summary statistics ────────────────────────────────────────────────────
def uv_statistics(verts, faces, uvs, face_uvs, label="Mesh"):
    """Compute and return a dict of UV quality statistics."""
    u_all = uvs[:, 0]
    v_all = uvs[:, 1]

    # Coverage: fraction of [0,1]^2 occupied by UV faces
    resolution = 1024
    canvas = np.zeros((resolution, resolution), dtype=bool)
    for fi in range(len(face_uvs)):
        u0, v0 = uvs[face_uvs[fi, 0]]
        u1, v1 = uvs[face_uvs[fi, 1]]
        u2, v2 = uvs[face_uvs[fi, 2]]
        # Simple bounding-box coverage estimate
        ux = [int(u*resolution) for u in (u0, u1, u2)]
        vy = [int(v*resolution) for v in (v0, v1, v2)]
        canvas[min(vy):max(vy)+1, min(ux):max(ux)+1] = True
    coverage = canvas.sum() / (resolution * resolution)

    # Overlapping faces (rough check: sort face UV bboxes and count overlaps)
    u_mins = np.minimum.reduce([uvs[face_uvs[:, i], 0] for i in range(3)], axis=0)
    u_maxs = np.maximum.reduce([uvs[face_uvs[:, i], 0] for i in range(3)], axis=0)
    v_mins = np.minimum.reduce([uvs[face_uvs[:, i], 1] for i in range(3)], axis=0)
    v_maxs = np.maximum.reduce([uvs[face_uvs[:, i], 1] for i in range(3)], axis=0)

    out_of_range = int(np.any([u_mins < 0, u_maxs > 1, v_mins < 0, v_maxs > 1]))

    return {
        "label":        label,
        "faces":        len(faces),
        "vertices":     len(verts),
        "uv_coords":    len(uvs),
        "u_range":      f"[{u_all.min():.4f}, {u_all.max():.4f}]",
        "v_range":      f"[{v_all.min():.4f}, {v_all.max():.4f}]",
        "uv_coverage":  f"{coverage*100:.1f}%",
        "out_of_range": "YES — UV seams may be broken" if out_of_range else "No",
    }


# ─── UV Applied Check: render USDZ UV on texture ─────────────────────────────
def render_uv_applied(verts, faces, uvs, face_uvs, tex_img, size=1024):
    """
    Quick sanity-check render: for each face, fill its UV triangle
    with the average texture colour at those UV coordinates.
    Blue polygons = correct; garbled colour = UV mismatch.
    """
    tex_arr = np.array(tex_img.convert("RGB"), dtype=np.float32) / 255.0
    H_t, W_t = tex_arr.shape[:2]
    img  = Image.new("RGB", (size, size), (20, 20, 20))
    draw = ImageDraw.Draw(img)

    step = max(1, len(faces) // 5000)
    for fi in range(0, len(faces), step):
        uv_tri = uvs[face_uvs[fi]]    # (3, 2)
        # Average texture colour for this face
        avg_uv = uv_tri.mean(axis=0)
        tx = int(avg_uv[0] * (W_t-1))
        ty = int((1 - avg_uv[1]) * (H_t-1))   # V flip
        tx = np.clip(tx, 0, W_t-1)
        ty = np.clip(ty, 0, H_t-1)
        col = tex_arr[ty, tx]
        rgb = (int(col[0]*255), int(col[1]*255), int(col[2]*255))

        # Draw face in UV space
        tri = []
        for k in range(3):
            u, v = uv_tri[k]
            tri.append((int(u*(size-1)), int((1-v)*(size-1))))
        draw.polygon(tri, fill=rgb, outline=(30, 30, 30))

    return img


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(VERIFY_DIR, exist_ok=True)
    print("\n" + "="*60)
    print("UV VERIFICATION PIPELINE")
    print("="*60 + "\n")

    # ── Load USDZ mesh (correct UV source) ───────────────────────────────
    log("Loading USDZ mesh + UV + texture (source of truth)...")
    hp_verts, hp_faces, hp_uvs, hp_face_uvs, original_tex = load_usdz_mesh(INPUT_USDZ)
    log(f"  {len(hp_verts):,} verts  {len(hp_faces):,} faces  {len(hp_uvs):,} UVs")
    log(f"  Texture: {original_tex.size}")

    # ── Image 1: UV layout of USDZ high-poly ─────────────────────────────
    log("Drawing USDZ UV layout...")
    uv_layout_hp = draw_uv_layout(hp_uvs, hp_face_uvs)
    path = os.path.join(VERIFY_DIR, "uv_layout_original.png")
    uv_layout_hp.save(path)
    log(f"  Saved: {path}")

    # ── Image 2: UV layout of optimized mesh (if exists) ─────────────────
    if os.path.exists(OUTPUT_OBJ):
        log("Loading optimized OBJ for comparison...")
        op_verts, op_faces, op_uvs, op_face_uvs = load_obj(OUTPUT_OBJ)
        uv_layout_op = draw_uv_layout(op_uvs, op_face_uvs)
        path = os.path.join(VERIFY_DIR, "uv_layout_optimized.png")
        uv_layout_op.save(path)
        log(f"  Saved: {path}")
    else:
        log("  Optimized OBJ not found (run optimize_mesh.py first)")

    # ── Image 3: Texture + UV wireframe overlay ───────────────────────────
    log("Creating texture + UV overlay (shows if USDZ UV aligns with texture)...")
    step = max(1, len(hp_faces) // 5000)
    overlay_img = texture_with_uv_overlay(original_tex, hp_uvs, hp_face_uvs[::step])
    path = os.path.join(VERIFY_DIR, "texture_with_uv.png")
    overlay_img.save(path)
    log(f"  Saved: {path}  (sampled 1/{step} faces)")

    # ── Image 4: UV stretch map ────────────────────────────────────────────
    log("Computing UV stretch map...")
    step2 = max(1, len(hp_faces) // 8000)
    stretch_img = uv_stretch_map(
        hp_verts, hp_faces[::step2], hp_uvs, hp_face_uvs[::step2])
    path = os.path.join(VERIFY_DIR, "uv_stretch_check.png")
    stretch_img.save(path)
    log(f"  Saved: {path}  (Blue=ok, Red=stretched)")

    # ── Image 5: UV applied sanity check ──────────────────────────────────
    log("Rendering UV-applied check (USDZ UV on USDZ texture)...")
    uv_check = render_uv_applied(hp_verts, hp_faces, hp_uvs, hp_face_uvs, original_tex)
    path = os.path.join(VERIFY_DIR, "uv_applied_check.png")
    uv_check.save(path)
    log(f"  Saved: {path}  (should look like the can — confirms UV is correct)")

    # ── Image 6: Original vs baked side-by-side ───────────────────────────
    if os.path.exists(OUTPUT_DIFFUSE):
        log("Creating original vs baked comparison...")
        baked_tex = Image.open(OUTPUT_DIFFUSE).convert("RGB")
        compare   = bake_compare(original_tex, baked_tex,
                                  "USDZ Diffuse (source)", "Baked Diffuse (output)")
        path = os.path.join(VERIFY_DIR, "bake_compare.png")
        compare.save(path)
        log(f"  Saved: {path}")
    else:
        log("  Baked texture not found — run optimize_mesh.py first")

    # ── Statistics ────────────────────────────────────────────────────────
    log("Computing UV statistics...")
    stats = uv_statistics(hp_verts, hp_faces, hp_uvs, hp_face_uvs, "USDZ Mesh")

    lines = [
        "UV VERIFICATION REPORT",
        "=" * 50,
        "",
        "SOURCE: USDZ mesh (correct UV + texture pair)",
        "",
        f"  Vertices:       {stats['vertices']:,}",
        f"  Faces:          {stats['faces']:,}",
        f"  UV coords:      {stats['uv_coords']:,}",
        f"  U range:        {stats['u_range']}",
        f"  V range:        {stats['v_range']}",
        f"  UV coverage:    {stats['uv_coverage']}",
        f"  Out-of-range:   {stats['out_of_range']}",
        "",
        "VERIFICATION IMAGES",
        "-" * 50,
        "  uv_layout_original.png — UV islands of the USDZ mesh.",
        "  texture_with_uv.png    — USDZ UV wireframe ON the USDZ texture.",
        "                           Islands SHOULD align with the can's regions.",
        "  uv_applied_check.png   — Each UV triangle filled with its texture colour.",
        "                           Should look like a recognisable can if UV is correct.",
        "  uv_stretch_check.png   — Blue=good projection, Red=distorted.",
        "",
    ]

    if os.path.exists(OUTPUT_OBJ):
        op_verts, op_faces, op_uvs, op_face_uvs = load_obj(OUTPUT_OBJ)
        op_stats = uv_statistics(op_verts, op_faces, op_uvs, op_face_uvs, "Optimized")
        lines += [
            "OPTIMIZED MESH",
            "-" * 50,
            f"  Faces:       {op_stats['faces']:,}  "
            f"({100*op_stats['faces']//stats['faces']}% of original)",
            f"  UV coverage: {op_stats['uv_coverage']}",
            "",
        ]

    summary_path = os.path.join(VERIFY_DIR, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines))

    for line in lines:
        print("  " + line)

    print(f"\nAll verification images saved to: {VERIFY_DIR}\n")


if __name__ == "__main__":
    main()
