import os
import math
import time
import platform
import numpy as np
import trimesh
import taichi as ti

if platform.system() == "Darwin":
    ti.init(arch=ti.metal)
else:
    ti.init(arch=ti.vulkan)

# ==============================================================================
# STL IMPORT SETTINGS
# ==============================================================================
CUSTOM_STL_PATH = "thinblades.stl"
PRE_ROT_X = 0.0
PRE_ROT_Y = 0.0
PRE_ROT_Z = 0.0
TARGET_MODEL_SIZE = 0.58
SCALE_MODE = "auto"

# ==============================================================================
# GRID
# ==============================================================================
NX, NY, NZ = 128, 64, 64
H = 1.0 / NY
DOMAIN_X, DOMAIN_Y, DOMAIN_Z = NX * H, NY * H, NZ * H
WORLD_CX, WORLD_CY, WORLD_CZ = 0.65, 0.5 * DOMAIN_Y, 0.5 * DOMAIN_Z

# ==============================================================================
# FIELDS
# ==============================================================================
vel = ti.Vector.field(3, dtype=ti.f32, shape=(NX, NY, NZ))
vel_hat = ti.Vector.field(3, dtype=ti.f32, shape=(NX, NY, NZ))
new_vel = ti.Vector.field(3, dtype=ti.f32, shape=(NX, NY, NZ))
p = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
div = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
p_coeff = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
vort_vec = ti.Vector.field(3, dtype=ti.f32, shape=(NX, NY, NZ))
vort = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))

solid = ti.field(dtype=ti.i32, shape=(NX, NY, NZ))
sdf = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
sdf_normal = ti.Vector.field(3, dtype=ti.f32, shape=(NX, NY, NZ))
solid_vel = ti.Vector.field(3, dtype=ti.f32, shape=(NX, NY, NZ))

T = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
T_hat = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
new_T = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
T_solid = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))

MAX_FACES = 40000
MAX_VERTS = 3 * MAX_FACES + 1
mesh_verts_base = ti.Vector.field(3, dtype=ti.f32, shape=MAX_VERTS)
mesh_verts_world = ti.Vector.field(3, dtype=ti.f32, shape=MAX_VERTS)
mesh_colors = ti.Vector.field(3, dtype=ti.f32, shape=MAX_VERTS)
mesh_indices = ti.field(dtype=ti.i32, shape=MAX_FACES * 3)
num_verts = ti.field(dtype=ti.i32, shape=())
num_faces = ti.field(dtype=ti.i32, shape=())

NUM_PARTICLES = 200000
BEAMS_Y = 30
BEAMS_Z = 15
particles = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
particle_colors = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)


# ==============================================================================
# STL LOADER
# ==============================================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SPHERE_NAME = "[Static] Aero Sphere"

user_stls = sorted(
    f for f in os.listdir(PROJECT_DIR)
    if f.lower().endswith(".stl") and f != "sample_f1_wing.stl"
)
if CUSTOM_STL_PATH in user_stls:
    user_stls.remove(CUSTOM_STL_PATH)
    user_stls.insert(0, CUSTOM_STL_PATH)
else:
    print(f"[STL Loader] WARNING: '{CUSTOM_STL_PATH}' not found in {PROJECT_DIR}")
stl_files = user_stls + [SPHERE_NAME]

cached_model_idx = -1
cached_raw_verts = None
cached_raw_faces = None


def ensure_sample_stl_exists(filepath: str):
    if os.path.exists(filepath):
        return
    main_wing = trimesh.creation.box(extents=[0.42, 0.05, 0.56], subdivisions=2)
    ep_left = trimesh.creation.box(extents=[0.46, 0.16, 0.018], subdivisions=1)
    ep_left.apply_translation([0.0, 0.01, -0.28])
    ep_right = trimesh.creation.box(extents=[0.46, 0.16, 0.018], subdivisions=1)
    ep_right.apply_translation([0.0, 0.01, 0.28])
    combined = trimesh.util.concatenate([main_wing, ep_left, ep_right])
    combined.export(filepath)


def load_and_normalize_mesh(mode_idx: int, rot_x: float, rot_y: float, rot_z: float):
    global cached_model_idx, cached_raw_verts, cached_raw_faces

    if mode_idx != cached_model_idx or cached_raw_verts is None:
        stl_name = stl_files[mode_idx % len(stl_files)]
        print(f"\n[STL Loader] ===== Loading: {stl_name} =====")

        if stl_name == SPHERE_NAME:
            mesh = trimesh.creation.icosphere(subdivisions=3)
        else:
            full_path = os.path.join(PROJECT_DIR, stl_name)
            if stl_name == "sample_f1_wing.stl":
                ensure_sample_stl_exists(full_path)
            mesh = trimesh.load_mesh(full_path, force="mesh")

        print(f"[STL Loader]   Raw: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")
        bb = mesh.bounds
        dims_raw = bb[1] - bb[0]
        aspect = float(dims_raw.max() / max(dims_raw.min(), 1e-6))
        print(f"[STL Loader]   Raw bbox: "
              f"{dims_raw[0]:.3f} x {dims_raw[1]:.3f} x {dims_raw[2]:.3f} m "
              f"(aspect {aspect:.1f}:1)")

        # ---- Decimation chain with fallback ----
        if len(mesh.faces) > MAX_FACES:
            decimated = False
            try:
                import fast_simplification  # noqa: F401
                mesh_try = mesh.simplify_quadric_decimation(face_count=MAX_FACES - 100)
                if len(mesh_try.faces) <= MAX_FACES:
                    mesh = mesh_try
                    decimated = True
                    print(f"[STL Loader]   Decimated (quadric): "
                          f"{len(mesh.vertices)} verts, {len(mesh.faces)} faces")
            except Exception:
                pass

            if not decimated:
                print("[STL Loader]   Voxel fallback...")
                pitch = float(np.max(mesh.extents)) / 40.0
                best = None
                for _ in range(12):
                    try:
                        candidate = mesh.voxelized(pitch=pitch).fill().marching_cubes
                        n_f = len(candidate.faces)
                        if best is None or n_f < len(best.faces):
                            best = candidate
                        if n_f <= MAX_FACES:
                            mesh = candidate
                            decimated = True
                            print(f"[STL Loader]   Voxel pitch={pitch:.4f} → "
                                  f"{n_f} faces")
                            break
                        pitch *= 1.35
                    except Exception:
                        pitch *= 1.5
                if not decimated and best is not None:
                    mesh = best
                    print(f"[STL Loader]   Voxel decimation gave {len(mesh.faces)} faces "
                          f"(target {MAX_FACES})")

            if len(mesh.faces) > MAX_FACES:
                raise RuntimeError(
                    f"'{stl_name}' still has {len(mesh.faces)} faces after decimation.\n"
                    "Fix: pip install fast-simplification  (or raise MAX_FACES)"
                )

        v = np.array(mesh.vertices, dtype=np.float32)
        f = np.array(mesh.faces, dtype=np.int32)

        if len(v) > MAX_VERTS - 1:
            raise RuntimeError(
                f"'{stl_name}' has {len(v)} verts (limit {MAX_VERTS - 1})."
            )

        v -= 0.5 * (v.min(axis=0) + v.max(axis=0))
        extents = v.max(axis=0) - v.min(axis=0)
        max_extent = float(np.max(extents))
        sorted_ext = np.sort(extents)

        if SCALE_MODE == "chord":
            ref = float(sorted_ext[-2]) if sorted_ext[-2] > 1e-6 else max_extent
            scale_tag = "chord"
        elif SCALE_MODE == "auto":
            if sorted_ext[-1] > 3.0 * max(sorted_ext[-2], 1e-6):
                ref = float(sorted_ext[-2])
                scale_tag = "auto→chord"
            else:
                ref = max_extent
                scale_tag = "auto→span"
        else:
            ref = max_extent
            scale_tag = "span"

        if ref > 1e-6:
            v *= TARGET_MODEL_SIZE / ref
        print(f"[STL Loader]   Scaled by {scale_tag}: ref = {ref:.4f} m")

        # ---- SAFETY: remap faces to valid vertex range ----
        used = np.unique(f)
        remap = np.full(len(v), -1, dtype=np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        v = v[used]
        f = remap[f]

        final_dims = v.max(axis=0) - v.min(axis=0)
        cells_thin = float(final_dims.min() / H)
        print(f"[STL Loader]   Final bbox: "
              f"{final_dims[0]:.3f} x {final_dims[1]:.3f} x {final_dims[2]:.3f} m")
        print(f"[STL Loader]   Cell size ~{H:.4f} m | thinnest axis = {cells_thin:.1f} cells")
        if cells_thin < 2.0:
            print("[STL Loader]   *** WARNING: thinnest axis under 2 cells ***")
        print(f"[STL Loader] ===== Ready: {len(v)} verts, {len(f)} faces =====\n")

        cached_raw_verts = v
        cached_raw_faces = f
        cached_model_idx = mode_idx

    # Pre-rotate
    rx, ry, rz = np.radians(rot_x), np.radians(rot_y), np.radians(rot_z)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_x_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)

    verts = cached_raw_verts @ rot_x_m.T @ rot_y_m.T @ rot_z_m.T
    faces = cached_raw_faces

    n_v = len(verts)
    n_f = len(faces)
    num_verts[None] = n_v
    num_faces[None] = n_f

    padded_verts = np.full((MAX_VERTS, 3), -100.0, dtype=np.float32)
    padded_verts[:n_v] = verts[:n_v]
    mesh_verts_base.from_numpy(padded_verts)

    padded_indices = np.full(MAX_FACES * 3, MAX_VERTS - 1, dtype=np.int32)
    padded_indices[: n_f * 3] = faces[:n_f].flatten()
    mesh_indices.from_numpy(padded_indices)


# ==============================================================================
# GEOMETRY KERNELS
# ==============================================================================
@ti.func
def point_triangle_distance(p_pt, a, b, c):
    ab = b - a
    ac = c - a
    ap = p_pt - a
    d1 = ab.dot(ap)
    d2 = ac.dot(ap)
    d3 = ab.dot(p_pt - b)
    d4 = ac.dot(p_pt - b)
    d5 = ab.dot(p_pt - c)
    d6 = ac.dot(p_pt - c)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    closest = a
    if d1 <= 0.0 and d2 <= 0.0:
        closest = a
    elif d3 >= 0.0 and d4 <= d3:
        closest = b
    elif vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3 + 1e-8)
        closest = a + v * ab
    elif d6 >= 0.0 and d5 <= d6:
        closest = c
    elif vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6 + 1e-8)
        closest = a + w * ac
    elif va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-8)
        closest = b + w * (c - b)
    else:
        denom = 1.0 / (va + vb + vc + 1e-8)
        v = vb * denom
        w = vc * denom
        closest = a + ab * v + ac * w
    return (p_pt - closest).norm()


@ti.func
def transform_vertex(v, cs_s, sn_s, cx_r, sx_r, cy_r, sy_r, cz_r, sz_r, center):
    v1 = ti.Vector([v[0], v[1] * cs_s - v[2] * sn_s, v[1] * sn_s + v[2] * cs_s])
    v2 = ti.Vector([v1[0], v1[1] * cx_r - v1[2] * sx_r, v1[1] * sx_r + v1[2] * cx_r])
    v3 = ti.Vector([v2[0] * cy_r + v2[2] * sy_r, v2[1], -v2[0] * sy_r + v2[2] * cy_r])
    v4 = ti.Vector([v3[0] * cz_r - v3[1] * sz_r, v3[0] * sz_r + v3[1] * cz_r, v3[2]])
    return v4 + center


@ti.kernel
def update_mesh_and_sdf(euler_x: float, euler_y: float, euler_z: float,
                        spin_deg: float, omega: float,
                        px: float, py: float, pz: float,
                        T_blade: float, T_inlet: float):
    rx = euler_x * (math.pi / 180.0)
    ry = euler_y * (math.pi / 180.0)
    rz = euler_z * (math.pi / 180.0)
    cx_r, sx_r = ti.cos(rx), ti.sin(rx)
    cy_r, sy_r = ti.cos(ry), ti.sin(ry)
    cz_r, sz_r = ti.cos(rz), ti.sin(rz)

    spin = spin_deg * (math.pi / 180.0)
    cs_s, sn_s = ti.cos(spin), ti.sin(spin)

    axis_x = cy_r * cz_r
    axis_y = cy_r * sz_r
    axis_z = -sy_r
    spin_axis = ti.Vector([axis_x, axis_y, axis_z])
    center = ti.Vector([px, py, pz])

    for i in range(MAX_VERTS):
        if i < num_verts[None]:
            mesh_verts_world[i] = transform_vertex(
                mesh_verts_base[i], cs_s, sn_s,
                cx_r, sx_r, cy_r, sy_r, cz_r, sz_r, center
            )
        else:
            mesh_verts_world[i] = ti.Vector([-100.0, -100.0, -100.0])

    for i, j, k in solid:
        solid[i, j, k] = 0
        sdf[i, j, k] = 10.0
        solid_vel[i, j, k] = ti.Vector([0.0, 0.0, 0.0])

    for f in range(num_faces[None]):
        a = mesh_verts_world[mesh_indices[f * 3 + 0]]
        b = mesh_verts_world[mesh_indices[f * 3 + 1]]
        c = mesh_verts_world[mesh_indices[f * 3 + 2]]
        min_b = ti.min(ti.min(a, b), c)
        max_b = ti.max(ti.max(a, b), c)
        i0 = ti.max(int(min_b[0] / H) - 1, 0)
        i1 = ti.min(int(max_b[0] / H) + 2, NX)
        j0 = ti.max(int(min_b[1] / H) - 1, 0)
        j1 = ti.min(int(max_b[1] / H) + 2, NY)
        k0 = ti.max(int(min_b[2] / H) - 1, 0)
        k1 = ti.min(int(max_b[2] / H) + 2, NZ)
        for i, j, k in ti.ndrange((i0, i1), (j0, j1), (k0, k1)):
            cell_p = ti.Vector([(i + 0.5) * H, (j + 0.5) * H, (k + 0.5) * H])
            d = point_triangle_distance(cell_p, a, b, c)
            ti.atomic_min(sdf[i, j, k], d)

    for i, j, k in solid:
        if sdf[i, j, k] < 0.85 * H:
            solid[i, j, k] = 1
            r_vec = ti.Vector([(i + 0.5) * H - px,
                               (j + 0.5) * H - py,
                               (k + 0.5) * H - pz])
            sv = omega * spin_axis.cross(r_vec)
            solid_vel[i, j, k] = sv
            vel[i, j, k] = sv
            T_solid[i, j, k] = T_blade
            T[i, j, k] = T_blade
        else:
            if T[i, j, k] > T_blade - 0.001:
                T[i, j, k] = T_inlet

    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        gx = sdf[i + 1, j, k] - sdf[i - 1, j, k]
        gy = sdf[i, j + 1, k] - sdf[i, j - 1, k]
        gz = sdf[i, j, k + 1] - sdf[i, j, k - 1]
        g = ti.Vector([gx, gy, gz])
        norm = g.norm()
        if norm > 1e-6:
            sdf_normal[i, j, k] = g / norm
        else:
            sdf_normal[i, j, k] = ti.Vector([0.0, 1.0, 0.0])


@ti.kernel
def update_mesh_visual_only(euler_x: float, euler_y: float, euler_z: float,
                            spin_deg: float,
                            px: float, py: float, pz: float):
    rx = euler_x * (math.pi / 180.0)
    ry = euler_y * (math.pi / 180.0)
    rz = euler_z * (math.pi / 180.0)
    cx_r, sx_r = ti.cos(rx), ti.sin(rx)
    cy_r, sy_r = ti.cos(ry), ti.sin(ry)
    cz_r, sz_r = ti.cos(rz), ti.sin(rz)

    spin = spin_deg * (math.pi / 180.0)
    cs_s, sn_s = ti.cos(spin), ti.sin(spin)

    center = ti.Vector([px, py, pz])

    for i in range(MAX_VERTS):
        if i < num_verts[None]:
            mesh_verts_world[i] = transform_vertex(
                mesh_verts_base[i], cs_s, sn_s,
                cx_r, sx_r, cy_r, sy_r, cz_r, sz_r, center
            )
        else:
            mesh_verts_world[i] = ti.Vector([-100.0, -100.0, -100.0])


# ==============================================================================
# COLORMAPS
# ==============================================================================
@ti.func
def velocity_to_color(speed: float, max_speed: float):
    t = ti.min(ti.max(speed / (max_speed * 1.35 + 1e-5), 0.0), 1.0)
    r, g, b = 0.0, 0.0, 0.0
    if t < 0.25:
        s = t / 0.25
        r, g, b = 0.0, s, 1.0
    elif t < 0.5:
        s = (t - 0.25) / 0.25
        r, g, b = 0.0, 1.0, 1.0 - s
    elif t < 0.75:
        s = (t - 0.5) / 0.25
        r, g, b = s, 1.0, 0.0
    else:
        s = (t - 0.75) / 0.25
        r, g, b = 1.0, 1.0 - s, 0.0
    return ti.Vector([r, g, b])


@ti.func
def pressure_to_color(val: float, p_scale: float):
    t = ti.min(ti.max(val / (p_scale + 1e-5), -1.0), 1.0)
    norm_t = 0.5 * (t + 1.0)
    r, g, b = 0.0, 0.0, 0.0
    if norm_t < 0.33:
        s = norm_t / 0.33
        r, g, b = 0.1 * (1.0 - s), 0.3 * s, 1.0
    elif norm_t < 0.66:
        s = (norm_t - 0.33) / 0.33
        r, g, b = s * 0.8, 0.85, (1.0 - s) * 0.4
    else:
        s = (norm_t - 0.66) / 0.34
        r, g, b = 1.0, (1.0 - s) * 0.7, 0.05
    return ti.Vector([r, g, b])


@ti.func
def vorticity_to_color(mag: float, max_vort: float):
    t = ti.min(ti.max(mag / (max_vort + 1e-5), 0.0), 1.0)
    r, g, b = 0.0, 0.0, 0.0
    if t < 0.3:
        s = t / 0.3
        r, g, b = 0.05, 0.15 + 0.45 * s, 0.35 + 0.55 * s
    elif t < 0.7:
        s = (t - 0.3) / 0.4
        r, g, b = s * 0.9, 0.8 + 0.2 * s, 0.9 - s * 0.8
    else:
        s = (t - 0.7) / 0.3
        r, g, b = 1.0, 1.0, s
    return ti.Vector([r, g, b])


@ti.func
def temperature_to_color(T_val: float, T_cold: float, T_hot: float):
    t = ti.min(ti.max((T_val - T_cold) / (T_hot - T_cold + 1e-5), 0.0), 1.0)
    r, g, b = 0.0, 0.0, 0.0
    if t < 0.2:
        s = t / 0.2
        r, g, b = 0.15 * s, 0.02 * s, 0.02 * s
    elif t < 0.45:
        s = (t - 0.2) / 0.25
        r, g, b = 0.15 + 0.55 * s, 0.02 + 0.05 * s, 0.02
    elif t < 0.7:
        s = (t - 0.45) / 0.25
        r, g, b = 0.7 + 0.25 * s, 0.07 + 0.55 * s, 0.02
    elif t < 0.9:
        s = (t - 0.7) / 0.2
        r, g, b = 0.95 + 0.05 * s, 0.62 + 0.30 * s, 0.02 + 0.3 * s
    else:
        s = (t - 0.9) / 0.1
        r, g, b = 1.0, 0.92 + 0.08 * s, 0.32 + 0.68 * s
    return ti.Vector([r, g, b])


# ==============================================================================
# INTERPOLATION
# ==============================================================================
@ti.func
def sample_vector_field(f: ti.template(), pos):  # type: ignore
    gx = ti.min(ti.max(pos[0] / H - 0.5, 0.0), float(NX - 1.001))
    gy = ti.min(ti.max(pos[1] / H - 0.5, 0.0), float(NY - 1.001))
    gz = ti.min(ti.max(pos[2] / H - 0.5, 0.0), float(NZ - 1.001))
    i0, j0, k0 = int(gx), int(gy), int(gz)
    i1, j1, k1 = ti.min(i0 + 1, NX - 1), ti.min(j0 + 1, NY - 1), ti.min(k0 + 1, NZ - 1)
    fx, fy, fz = gx - i0, gy - j0, gz - k0
    c00 = f[i0, j0, k0] * (1 - fx) + f[i1, j0, k0] * fx
    c10 = f[i0, j1, k0] * (1 - fx) + f[i1, j1, k0] * fx
    c01 = f[i0, j0, k1] * (1 - fx) + f[i1, j0, k1] * fx
    c11 = f[i0, j1, k1] * (1 - fx) + f[i1, j1, k1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


@ti.func
def sample_vel(pos):
    return sample_vector_field(vel, pos)


@ti.func
def sample_scalar(f: ti.template(), pos):  # type: ignore
    gx = ti.min(ti.max(pos[0] / H - 0.5, 0.0), float(NX - 1.001))
    gy = ti.min(ti.max(pos[1] / H - 0.5, 0.0), float(NY - 1.001))
    gz = ti.min(ti.max(pos[2] / H - 0.5, 0.0), float(NZ - 1.001))
    i0, j0, k0 = int(gx), int(gy), int(gz)
    i1, j1, k1 = ti.min(i0 + 1, NX - 1), ti.min(j0 + 1, NY - 1), ti.min(k0 + 1, NZ - 1)
    fx, fy, fz = gx - i0, gy - j0, gz - k0
    c00 = f[i0, j0, k0] * (1 - fx) + f[i1, j0, k0] * fx
    c10 = f[i0, j1, k0] * (1 - fx) + f[i1, j1, k0] * fx
    c01 = f[i0, j0, k1] * (1 - fx) + f[i1, j0, k1] * fx
    c11 = f[i0, j1, k1] * (1 - fx) + f[i1, j1, k1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


# ==============================================================================
# INITIALIZATION
# ==============================================================================
@ti.kernel
def init_tunnel(inlet_speed: float, T_inlet: float):
    for i, j, k in vel:
        vel[i, j, k] = ti.Vector([inlet_speed, 0.0, 0.0])
        vel_hat[i, j, k] = ti.Vector([inlet_speed, 0.0, 0.0])
        p[i, j, k] = 0.0
        p_coeff[i, j, k] = 1.0 / 6.0
        vort[i, j, k] = 0.0
        vort_vec[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
        T[i, j, k] = T_inlet
        T_hat[i, j, k] = T_inlet
        T_solid[i, j, k] = T_inlet

    for idx in particles:
        beam_y = 0.10 + (idx % BEAMS_Y) * (0.80 / (BEAMS_Y - 1))
        beam_z = 0.15 + ((idx // BEAMS_Y) % BEAMS_Z) * (0.70 / (BEAMS_Z - 1))
        particles[idx] = ti.Vector([
            ti.random() * DOMAIN_X,
            (beam_y + (ti.random() - 0.5) * 0.005) * DOMAIN_Y,
            (beam_z + (ti.random() - 0.5) * 0.005) * DOMAIN_Z,
        ])


# ==============================================================================
# VELOCITY SOLVER
# ==============================================================================
@ti.kernel
def advect_bfecc_predictor(dt: float, inlet_speed: float):
    for i, j, k in vel:
        if solid[i, j, k] == 1:
            vel_hat[i, j, k] = solid_vel[i, j, k]
        elif i <= 1:
            vel_hat[i, j, k] = ti.Vector([inlet_speed, 0.0, 0.0])
        else:
            pos = ti.Vector([(i + 0.5) * H, (j + 0.5) * H, (k + 0.5) * H])
            back_pos = pos - vel[i, j, k] * dt
            vel_hat[i, j, k] = sample_vector_field(vel, back_pos)


@ti.kernel
def advect_bfecc_and_les(dt: float, inlet_speed: float, nu_0: float):
    cs_sq = (0.16 * H) ** 2
    inv_h2 = 1.0 / (H * H)
    for i, j, k in vel:
        if solid[i, j, k] == 1:
            new_vel[i, j, k] = solid_vel[i, j, k]
        elif i <= 1:
            new_vel[i, j, k] = ti.Vector([inlet_speed, 0.0, 0.0])
        elif i == NX - 1:
            u_conv = ti.max(inlet_speed, vel[NX - 2, j, k][0])
            cfl = ti.min(u_conv * dt / H, 0.8)
            new_vel[i, j, k] = vel[i, j, k] - cfl * (vel[i, j, k] - vel[i - 1, j, k])
        elif j == 0 or j == NY - 1 or k == 0 or k == NZ - 1:
            v = vel[i, ti.min(ti.max(j, 1), NY - 2), ti.min(ti.max(k, 1), NZ - 2)]
            if j == 0 or j == NY - 1:
                v[1] = 0.0
            if k == 0 or k == NZ - 1:
                v[2] = 0.0
            new_vel[i, j, k] = v
        else:
            pos = ti.Vector([(i + 0.5) * H, (j + 0.5) * H, (k + 0.5) * H])
            back_pos = pos - vel[i, j, k] * dt
            fwd_pos = pos + vel_hat[i, j, k] * dt
            v_orig = vel[i, j, k]
            v_star = vel_hat[i, j, k]
            v_tilde = sample_vector_field(vel_hat, fwd_pos)
            v_bfecc = v_star + 0.5 * (v_orig - v_tilde)
            v_min = ti.min(v_orig, v_star)
            v_max = ti.max(v_orig, v_star)
            v_adv = ti.min(ti.max(v_bfecc, v_min), v_max)
            nu_eff = nu_0 + cs_sq * vort[i, j, k]
            alpha = ti.min(nu_eff * dt * inv_h2, 0.14)
            lap_v = (
                vel[i + 1, j, k] + vel[i - 1, j, k]
                + vel[i, j + 1, k] + vel[i, j - 1, k]
                + vel[i, j, k + 1] + vel[i, j, k - 1]
                - 6.0 * v_orig
            )
            v_visc = v_adv + alpha * lap_v
            if 0.0 < sdf[i, j, k] < 1.2 * H:
                n = sdf_normal[i, j, k]
                v_rel = v_visc - solid_vel[i, j, k]
                vn = v_rel.dot(n)
                if vn < 0.0:
                    v_visc -= vn * n
            new_vel[i, j, k] = v_visc

    for i, j, k in vel:
        vel[i, j, k] = new_vel[i, j, k]


@ti.kernel
def compute_vorticity_and_confinement(dt: float, vc_eps: float):
    inv_2h = 0.5 / H
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if solid[i, j, k] == 0:
            dw_dy = (vel[i, j + 1, k][2] - vel[i, j - 1, k][2]) * inv_2h
            dv_dz = (vel[i, j, k + 1][1] - vel[i, j, k - 1][1]) * inv_2h
            du_dz = (vel[i, j, k + 1][0] - vel[i, j, k - 1][0]) * inv_2h
            dw_dx = (vel[i + 1, j, k][2] - vel[i - 1, j, k][2]) * inv_2h
            dv_dx = (vel[i + 1, j, k][1] - vel[i - 1, j, k][1]) * inv_2h
            du_dy = (vel[i, j + 1, k][0] - vel[i, j - 1, k][0]) * inv_2h
            w = ti.Vector([dw_dy - dv_dz, du_dz - dw_dx, dv_dx - du_dy])
            vort_vec[i, j, k] = w
            vort[i, j, k] = w.norm()
        else:
            vort_vec[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
            vort[i, j, k] = 0.0

    for i, j, k in ti.ndrange((2, NX - 2), (2, NY - 2), (2, NZ - 2)):
        if vc_eps > 1e-4 and solid[i, j, k] == 0 and sdf[i, j, k] > 1.2 * H:
            eta = ti.Vector([
                (vort[i + 1, j, k] - vort[i - 1, j, k]) * inv_2h,
                (vort[i, j + 1, k] - vort[i, j - 1, k]) * inv_2h,
                (vort[i, j, k + 1] - vort[i, j, k - 1]) * inv_2h,
            ])
            eta_norm = eta.norm()
            if eta_norm > 1e-5:
                N = eta / eta_norm
                f_vc = vc_eps * H * N.cross(vort_vec[i, j, k])
                vel[i, j, k] += dt * f_vc


# ==============================================================================
# TEMPERATURE SOLVER
# ==============================================================================
@ti.kernel
def advect_scalar_bfecc_predictor(dt: float, inlet_speed: float, T_inlet: float):
    for i, j, k in T:
        if solid[i, j, k] == 1:
            T_hat[i, j, k] = T_solid[i, j, k]
        elif i <= 1:
            T_hat[i, j, k] = T_inlet
        else:
            pos = ti.Vector([(i + 0.5) * H, (j + 0.5) * H, (k + 0.5) * H])
            back_pos = pos - vel[i, j, k] * dt
            T_hat[i, j, k] = sample_scalar(T, back_pos)


@ti.kernel
def advect_scalar_bfecc_and_diffuse(dt: float, inlet_speed: float,
                                    T_inlet: float, alpha: float):
    inv_h2 = 1.0 / (H * H)
    for i, j, k in T:
        if solid[i, j, k] == 1:
            new_T[i, j, k] = T_solid[i, j, k]
        elif i <= 1:
            new_T[i, j, k] = T_inlet
        elif i == NX - 1:
            u_conv = ti.max(inlet_speed, vel[NX - 2, j, k][0])
            cfl = ti.min(u_conv * dt / H, 0.8)
            new_T[i, j, k] = T[i, j, k] - cfl * (T[i, j, k] - T[i - 1, j, k])
        elif j == 0 or j == NY - 1 or k == 0 or k == NZ - 1:
            new_T[i, j, k] = T[i, ti.min(ti.max(j, 1), NY - 2),
                                ti.min(ti.max(k, 1), NZ - 2)]
        else:
            pos = ti.Vector([(i + 0.5) * H, (j + 0.5) * H, (k + 0.5) * H])
            back_pos = pos - vel[i, j, k] * dt
            fwd_pos = pos + vel_hat[i, j, k] * dt
            T_orig = T[i, j, k]
            T_star = T_hat[i, j, k]
            T_tilde = sample_scalar(T_hat, fwd_pos)
            T_bfecc = T_star + 0.5 * (T_orig - T_tilde)
            T_min = ti.min(T_orig, T_star)
            T_max = ti.max(T_orig, T_star)
            T_adv = ti.min(ti.max(T_bfecc, T_min), T_max)
            lap_T = (
                T[i + 1, j, k] + T[i - 1, j, k]
                + T[i, j + 1, k] + T[i, j - 1, k]
                + T[i, j, k + 1] + T[i, j, k - 1]
                - 6.0 * T_orig
            )
            diff_coeff = ti.min(alpha * dt * inv_h2, 0.14)
            new_T[i, j, k] = T_adv + diff_coeff * lap_T

    for i, j, k in T:
        T[i, j, k] = new_T[i, j, k]


@ti.kernel
def apply_buoyancy(dt: float, beta: float, g_eff: float, T_ref: float):
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if solid[i, j, k] == 0:
            vel[i, j, k][1] += -beta * (T[i, j, k] - T_ref) * g_eff * dt


@ti.kernel
def solve_solid_conduction(dt: float, alpha_solid: float, T_blade: float):
    inv_h2 = 1.0 / (H * H)
    coeff = ti.min(alpha_solid * dt * inv_h2, 0.14)
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if solid[i, j, k] == 1:
            Ts_xp = T_solid[i + 1, j, k] if solid[i + 1, j, k] == 1 else T[i + 1, j, k]
            Ts_xm = T_solid[i - 1, j, k] if solid[i - 1, j, k] == 1 else T[i - 1, j, k]
            Ts_yp = T_solid[i, j + 1, k] if solid[i, j + 1, k] == 1 else T[i, j + 1, k]
            Ts_ym = T_solid[i, j - 1, k] if solid[i, j - 1, k] == 1 else T[i, j - 1, k]
            Ts_zp = T_solid[i, j, k + 1] if solid[i, j, k + 1] == 1 else T[i, j, k + 1]
            Ts_zm = T_solid[i, j, k - 1] if solid[i, j, k - 1] == 1 else T[i, j, k - 1]
            lap = Ts_xp + Ts_xm + Ts_yp + Ts_ym + Ts_zp + Ts_zm - 6.0 * T_solid[i, j, k]
            new_val = T_solid[i, j, k] + coeff * lap
            T_solid[i, j, k] = ti.min(ti.max(new_val, 200.0), T_blade)


@ti.kernel
def couple_wall_temperature():
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if solid[i, j, k] == 0 and sdf[i, j, k] < 1.2 * H:
            Ts = T[i, j, k]
            count = 0.0
            if i + 1 < NX and solid[i + 1, j, k] == 1:
                Ts += T_solid[i + 1, j, k]; count += 1.0
            if i - 1 >= 0 and solid[i - 1, j, k] == 1:
                Ts += T_solid[i - 1, j, k]; count += 1.0
            if j + 1 < NY and solid[i, j + 1, k] == 1:
                Ts += T_solid[i, j + 1, k]; count += 1.0
            if j - 1 >= 0 and solid[i, j - 1, k] == 1:
                Ts += T_solid[i, j - 1, k]; count += 1.0
            if k + 1 < NZ and solid[i, j, k + 1] == 1:
                Ts += T_solid[i, j, k + 1]; count += 1.0
            if k - 1 >= 0 and solid[i, j, k - 1] == 1:
                Ts += T_solid[i, j, k - 1]; count += 1.0
            if count > 0.0:
                T[i, j, k] = 0.7 * T[i, j, k] + 0.3 * (Ts / (count + 1.0))


# ==============================================================================
# PRESSURE PROJECTION
# ==============================================================================
@ti.kernel
def compute_divergence_and_weights():
    inv_2h = 0.5 / H
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if solid[i, j, k] == 0:
            du = vel[i + 1, j, k][0] - vel[i - 1, j, k][0]
            dv = vel[i, j + 1, k][1] - vel[i, j - 1, k][1]
            dw = vel[i, j, k + 1][2] - vel[i, j, k - 1][2]
            div[i, j, k] = -inv_2h * H * H * (du + dv + dw)
            n_f = 0.0
            if solid[i + 1, j, k] == 0:
                n_f += 1.0
            if solid[i - 1, j, k] == 0 and i > 1:
                n_f += 1.0
            if solid[i, j + 1, k] == 0 and j < NY - 2:
                n_f += 1.0
            if solid[i, j - 1, k] == 0 and j > 1:
                n_f += 1.0
            if solid[i, j, k + 1] == 0 and k < NZ - 2:
                n_f += 1.0
            if solid[i, j, k - 1] == 0 and k > 1:
                n_f += 1.0
            p_coeff[i, j, k] = 1.0 / ti.max(n_f, 1.0)
        else:
            div[i, j, k] = 0.0
            p[i, j, k] = 0.0
            p_coeff[i, j, k] = 0.0


@ti.kernel
def solve_pressure_sor_rb(parity: int, omega_sor: float):
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if (i + j + k) % 2 == parity and solid[i, j, k] == 0:
            p_sum = (
                p[i + 1, j, k] + p[i - 1, j, k]
                + p[i, j + 1, k] + p[i, j - 1, k]
                + p[i, j, k + 1] + p[i, j, k - 1]
            )
            p_target = (div[i, j, k] + p_sum) * p_coeff[i, j, k]
            p[i, j, k] += omega_sor * (p_target - p[i, j, k])


@ti.kernel
def project_velocity_neumann():
    inv_2h = 0.5 / H
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if solid[i, j, k] == 0:
            p_c = p[i, j, k]
            p_xp = p[i + 1, j, k] if solid[i + 1, j, k] == 0 else p_c
            p_xm = p[i - 1, j, k] if (i > 1 and solid[i - 1, j, k] == 0) else p_c
            p_yp = p[i, j + 1, k] if (j < NY - 2 and solid[i, j + 1, k] == 0) else p_c
            p_ym = p[i, j - 1, k] if (j > 1 and solid[i, j - 1, k] == 0) else p_c
            p_zp = p[i, j, k + 1] if (k < NZ - 2 and solid[i, j, k + 1] == 0) else p_c
            p_zm = p[i, j, k - 1] if (k > 1 and solid[i, j, k - 1] == 0) else p_c
            grad_p = inv_2h * ti.Vector([p_xp - p_xm, p_yp - p_ym, p_zp - p_zm])
            vel[i, j, k] -= grad_p
        else:
            vel[i, j, k] = solid_vel[i, j, k]


# ==============================================================================
# VISUALIZATION
# ==============================================================================
@ti.kernel
def update_mesh_surface_pressure(p_scale: float, show_temperature: int,
                                 T_inlet: float, T_blade: float):
    for idx in range(num_verts[None]):
        pos = mesh_verts_world[idx]
        gi = ti.min(ti.max(int(pos[0] / H), 1), NX - 2)
        gj = ti.min(ti.max(int(pos[1] / H), 1), NY - 2)
        gk = ti.min(ti.max(int(pos[2] / H), 1), NZ - 2)
        n = sdf_normal[gi, gj, gk]
        probe_pos = pos + n * (1.4 * H)
        if show_temperature == 1:
            val = sample_scalar(T, probe_pos)
            mesh_colors[idx] = temperature_to_color(val, T_inlet, T_blade)
        else:
            val = sample_scalar(p, probe_pos)
            mesh_colors[idx] = pressure_to_color(val, p_scale)


@ti.kernel
def step_particles(dt: float, inlet_speed: float, mode: int,
                   p_scale: float, T_inlet: float, T_blade: float):
    for idx in particles:
        pos = particles[idx]
        v = sample_vel(pos)
        mid_pos = pos + 0.5 * dt * v
        v_mid = sample_vel(mid_pos)
        pos += dt * v_mid

        gi, gj, gk = int(pos[0] / H), int(pos[1] / H), int(pos[2] / H)
        if 0 <= gi < NX and 0 <= gj < NY and 0 <= gk < NZ:
            d = sdf[gi, gj, gk]
            if d < 0.6 * H:
                pos += sdf_normal[gi, gj, gk] * (0.8 * H - d)

        if (pos[0] >= DOMAIN_X - 2 * H or pos[0] <= 0.0
                or pos[1] <= H or pos[1] >= DOMAIN_Y - H
                or pos[2] <= H or pos[2] >= DOMAIN_Z - H):
            beam_y = 0.10 + (idx % BEAMS_Y) * (0.80 / (BEAMS_Y - 1))
            beam_z = 0.15 + ((idx // BEAMS_Y) % BEAMS_Z) * (0.70 / (BEAMS_Z - 1))
            pos = ti.Vector([
                0.02 + ti.random() * 0.03,
                (beam_y + (ti.random() - 0.5) * 0.005) * DOMAIN_Y,
                (beam_z + (ti.random() - 0.5) * 0.005) * DOMAIN_Z,
            ])
            v_mid = ti.Vector([inlet_speed, 0.0, 0.0])

        particles[idx] = pos

        if mode == 0:
            particle_colors[idx] = velocity_to_color(v_mid.norm(), inlet_speed)
        elif mode == 1:
            p_val = sample_scalar(p, pos)
            particle_colors[idx] = pressure_to_color(p_val, p_scale)
        elif mode == 2:
            vort_val = sample_scalar(vort, pos)
            particle_colors[idx] = vorticity_to_color(vort_val, inlet_speed * 12.0)
        else:
            T_val = sample_scalar(T, pos)
            particle_colors[idx] = temperature_to_color(T_val, T_inlet, T_blade)


# ==============================================================================
# MAIN
# ==============================================================================
current_shape = 0
inlet_speed = 2.2
reynolds_num = 2500.0
prandtl_num = 0.71
vc_eps = 2.4
sor_omega = 1.72
p_radius = 0.0022
view_mode = 0
rot_x, rot_y, rot_z = PRE_ROT_X, PRE_ROT_Y, PRE_ROT_Z

model_px, model_py, model_pz = WORLD_CX, WORLD_CY, WORLD_CZ
model_ex, model_ey, model_ez = 0.0, 0.0, 0.0

is_rotor_mode = False
spin_speed = 8.0
spin_angle = 0.0
spin_angle_visual = 0.0
visual_spin_multiplier = 6.0
SDF_REBUILD_INTERVAL = 4
sdf_rebuild_counter = 0

T_inlet = 300.0
T_blade = 900.0
thermal_diffusion_on = True
buoyancy_on = True
cht_on = True
beta_boussinesq = 1.0 / 300.0
g_eff = 0.3
alpha_solid_factor = 20.0

TARGET_FPS = 30
FRAME_BUDGET = 1.0 / TARGET_FPS
sor_iters_base = max(12, NX // 16)
sor_iters = sor_iters_base
adaptive_sor_enabled = True
camera_follow = True


def refresh_geometry():
    omega = spin_speed if is_rotor_mode else 0.0
    update_mesh_and_sdf(model_ex, model_ey, model_ez,
                        spin_angle, omega,
                        model_px, model_py, model_pz,
                        T_blade, T_inlet)


def update_visual_mesh():
    update_mesh_visual_only(model_ex, model_ey, model_ez,
                            spin_angle_visual,
                            model_px, model_py, model_pz)


def reset_model():
    global model_px, model_py, model_pz
    global model_ex, model_ey, model_ez, spin_angle, spin_angle_visual
    model_px, model_py, model_pz = WORLD_CX, WORLD_CY, WORLD_CZ
    model_ex, model_ey, model_ez = 0.0, 0.0, 0.0
    spin_angle = 0.0
    spin_angle_visual = 0.0
    refresh_geometry()


mode_labels = ["Velocity", "Pressure (Cp)", "Vorticity (Curl)", "Temperature (K)"]
shape_names = stl_files

cam_presets = {
    "1": ("Side (Profile)", (WORLD_CX, WORLD_CY, WORLD_CZ + 1.85)),
    "2": ("Front (Inlet)", (WORLD_CX - 1.85, WORLD_CY, WORLD_CZ)),
    "3": ("Back (Wake)", (WORLD_CX + 1.85, WORLD_CY, WORLD_CZ)),
    "4": ("Top (Planform)", (WORLD_CX, WORLD_CY + 1.85, WORLD_CZ + 0.001)),
    "5": ("Dimetric 3D", (WORLD_CX + 1.05, WORLD_CY + 0.65, WORLD_CZ + 1.45)),
    "6": ("Far 3D Overview", (WORLD_CX + 1.70, WORLD_CY + 1.20, WORLD_CZ + 2.00)),
}

print(f"[M2 Air Tuned] Grid: {NX}x{NY}x{NZ} = {NX*NY*NZ/1e6:.2f}M cells")
print(f"[M2 Air Tuned] Visual spin boost: x{visual_spin_multiplier}")
print(f"[M2 Air Tuned] SDF rebuild every {SDF_REBUILD_INTERVAL} frames while spinning")

init_tunnel(inlet_speed, T_inlet)
load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)
refresh_geometry()

window = ti.ui.Window("3D Wind Tunnel - Taichi CFD (6-DOF + HEAT + SPIN BOOST)",
                      (1280, 720), vsync=True)
canvas = window.get_canvas()
canvas.set_background_color((0.03, 0.04, 0.07))
scene = window.get_scene()
camera = ti.ui.Camera()
camera.position(*cam_presets["5"][1])
camera.lookat(model_px, model_py, model_pz)

prev_v_pressed = False
prev_cam_keys = {key: False for key in cam_presets}

fps_history = []
last_fps_update = time.time()
current_fps = 60.0


while window.running:
    frame_start = time.time()
    pose_changed = False
    model_moved_this_frame = False

    v_pressed = window.is_pressed("v")
    if v_pressed and not prev_v_pressed:
        view_mode = (view_mode + 1) % 4
    prev_v_pressed = v_pressed

    for key in cam_presets:
        pressed = window.is_pressed(key)
        if pressed and not prev_cam_keys[key]:
            camera.position(*cam_presets[key][1])
            if camera_follow:
                camera.lookat(model_px, model_py, model_pz)
            else:
                camera.lookat(WORLD_CX, WORLD_CY, WORLD_CZ)
        prev_cam_keys[key] = pressed

    p_scale = 0.5 * (inlet_speed ** 2) * 0.45

    with window.GUI.sub_window("CFD Controls (6-DOF + HEAT + SPIN BOOST)",
                               0.02, 0.02, 0.38, 0.96) as gui:
        gui.text(f"Grid: {NX}x{NY}x{NZ}  ({NX*NY*NZ/1e6:.2f}M cells)")
        gui.text(f"FPS: {current_fps:5.1f}  |  SOR iters: {sor_iters}")

        inlet_speed = gui.slider_float("Wind Speed (m/s)", inlet_speed, 0.5, 20.0)
        reynolds_num = gui.slider_float("Reynolds Number", reynolds_num, 200.0, 10000.0)
        vc_eps = gui.slider_float("Vorticity Confinement", vc_eps, 0.0, 5.0)

        gui.text("====== MODEL POSITION ======")
        pos_range = 0.30
        new_px = gui.slider_float("Position X", model_px, WORLD_CX - pos_range, WORLD_CX + pos_range)
        new_py = gui.slider_float("Position Y", model_py, WORLD_CY - pos_range, WORLD_CY + pos_range)
        new_pz = gui.slider_float("Position Z", model_pz, WORLD_CZ - pos_range, WORLD_CZ + pos_range)

        gui.text("====== MODEL ORIENTATION ======")
        new_ex = gui.slider_float("Roll  (about X)", model_ex, -180.0, 180.0)
        new_ey = gui.slider_float("Pitch (about Y)", model_ey, -90.0, 90.0)
        new_ez = gui.slider_float("Yaw   (about Z)", model_ez, -180.0, 180.0)

        if gui.button("RESET POSITION & ROTATION"):
            reset_model()
            new_px, new_py, new_pz = model_px, model_py, model_pz
            new_ex, new_ey, new_ez = model_ex, model_ey, model_ez
            model_moved_this_frame = True

        if gui.button("Center camera on model"):
            camera.position(model_px + 1.05, model_py + 0.65, model_pz + 1.45)
            camera.lookat(model_px, model_py, model_pz)
            model_moved_this_frame = True

        camera_follow = gui.checkbox("Camera follows model", camera_follow)

        if (abs(new_px - model_px) > 1e-4 or abs(new_py - model_py) > 1e-4
                or abs(new_pz - model_pz) > 1e-4 or abs(new_ex - model_ex) > 1e-3
                or abs(new_ey - model_ey) > 1e-3 or abs(new_ez - model_ez) > 1e-3):
            model_px, model_py, model_pz = new_px, new_py, new_pz
            model_ex, model_ey, model_ez = new_ex, new_ey, new_ez
            pose_changed = True
            model_moved_this_frame = True
            refresh_geometry()

        gui.text("----------- THERMAL -----------")
        T_inlet = gui.slider_float("T inflow (K)", T_inlet, 200.0, 500.0)
        T_blade = gui.slider_float("T blade  (K)", T_blade, 400.0, 1500.0)
        thermal_diffusion_on = gui.checkbox("L2: Thermal diffusion", thermal_diffusion_on)
        prandtl_num = gui.slider_float("   Prandtl", prandtl_num, 0.3, 2.0)
        buoyancy_on = gui.checkbox("L3: Boussinesq buoyancy", buoyancy_on)
        if buoyancy_on:
            g_eff = gui.slider_float("   g_eff (m/s^2)", g_eff, 0.0, 2.0)
        cht_on = gui.checkbox("L4: Conjugate heat transfer", cht_on)
        if cht_on:
            alpha_solid_factor = gui.slider_float("   k_solid factor", alpha_solid_factor,
                                                  1.0, 50.0)

        gui.text("----------- PHYSICS -----------")
        mode_str = "SPINNING ROTOR" if is_rotor_mode else "STATIC OBJECT"
        gui.text(f"Physics Mode: {mode_str}")
        if gui.button("Toggle Static / Spinning Rotor"):
            is_rotor_mode = not is_rotor_mode
            if not is_rotor_mode:
                spin_angle = 0.0
                spin_angle_visual = 0.0
            refresh_geometry()

        if is_rotor_mode:
            spin_speed = gui.slider_float("Rotor Spin (rad/s)", spin_speed, -20.0, 20.0)
            visual_spin_multiplier = gui.slider_float(
                "Visual Spin Boost", visual_spin_multiplier, 1.0, 30.0
            )
            gui.text(f"  Effective visual rate: "
                     f"{spin_speed * visual_spin_multiplier:.1f} rad/s")
        else:
            gui.text("Rotor Spin: Locked (0 rad/s)")

        p_radius = gui.slider_float("Particle Radius", p_radius, 0.0005, 0.0040)

        gui.text("----------- MESH -----------")
        gui.text(f"Active: {shape_names[current_shape]}")
        if gui.button("Switch CAD Model"):
            current_shape = (current_shape + 1) % len(stl_files)
            if shape_names[current_shape] == SPHERE_NAME:
                is_rotor_mode = False
                spin_angle = 0.0
                spin_angle_visual = 0.0
            load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)
            refresh_geometry()

        gui.text("STL pre-rotate (CAD orientation):")
        if gui.button("Pre-Rotate X +90"):
            rot_x = (rot_x + 90.0) % 360.0
            load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)
            refresh_geometry()
        if gui.button("Pre-Rotate Y +90"):
            rot_y = (rot_y + 90.0) % 360.0
            load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)
            refresh_geometry()
        if gui.button("Pre-Rotate Z +90"):
            rot_z = (rot_z + 90.0) % 360.0
            load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)
            refresh_geometry()

        gui.text("----------- PERFORMANCE -----------")
        adaptive_sor_enabled = gui.checkbox("Adaptive SOR", adaptive_sor_enabled)
        if gui.button("Force SOR = 12"):
            sor_iters = 12
        if gui.button("Force SOR = 16"):
            sor_iters = 16

        gui.text(f"Particle Mode [V]: {mode_labels[view_mode]}")
        if gui.button("Toggle Mode"):
            view_mode = (view_mode + 1) % 4

        gui.text("Camera Presets [1-6]:")
        for key in cam_presets:
            if gui.button(f"[{key}] {cam_presets[key][0]}"):
                camera.position(*cam_presets[key][1])
                if camera_follow:
                    camera.lookat(model_px, model_py, model_pz)
                else:
                    camera.lookat(WORLD_CX, WORLD_CY, WORLD_CZ)

    dt = 0.5 * H / max(inlet_speed, 0.1)

    # ---- Rotor spin: physical + visual ----
    if is_rotor_mode and abs(spin_speed) > 0.05:
        spin_angle = (spin_angle + math.degrees(spin_speed * dt)) % 360.0
        spin_angle_visual = (spin_angle_visual +
                             math.degrees(spin_speed * dt * visual_spin_multiplier)) % 360.0

        sdf_rebuild_counter = (sdf_rebuild_counter + 1) % SDF_REBUILD_INTERVAL
        if sdf_rebuild_counter == 0 and not pose_changed:
            refresh_geometry()

    update_visual_mesh()

    nu_0 = (inlet_speed * TARGET_MODEL_SIZE) / max(reynolds_num, 100.0)
    alpha_fluid = nu_0 / max(prandtl_num, 0.1)
    alpha_solid = alpha_fluid * alpha_solid_factor

    advect_bfecc_predictor(dt, inlet_speed)
    advect_bfecc_and_les(dt, inlet_speed, nu_0)
    compute_vorticity_and_confinement(dt, vc_eps)

    advect_scalar_bfecc_predictor(dt, inlet_speed, T_inlet)
    if thermal_diffusion_on:
        advect_scalar_bfecc_and_diffuse(dt, inlet_speed, T_inlet, alpha_fluid)
    else:
        advect_scalar_bfecc_and_diffuse(dt, inlet_speed, T_inlet, 0.0)

    if buoyancy_on:
        apply_buoyancy(dt, beta_boussinesq, g_eff, T_inlet)

    compute_divergence_and_weights()
    for _ in range(sor_iters):
        solve_pressure_sor_rb(0, sor_omega)
        solve_pressure_sor_rb(1, sor_omega)
    project_velocity_neumann()

    if cht_on:
        solve_solid_conduction(dt, alpha_solid, T_blade)
        couple_wall_temperature()

    show_T_on_mesh = 1 if view_mode == 3 else 0
    update_mesh_surface_pressure(p_scale, show_T_on_mesh, T_inlet, T_blade)
    step_particles(dt, inlet_speed, view_mode, p_scale, T_inlet, T_blade)

    # ========================================================================
    # CAMERA — FIX APPLIED HERE
    # Only recenter when (a) camera_follow is on, (b) RMB is NOT held, and
    # (c) the model actually moved this frame (slider drag / reset / center).
    # This lets RMB orbit freely without the lookat() snapping it back.
    # ========================================================================
    camera.track_user_inputs(window, movement_speed=0.03, hold_key=ti.ui.RMB)
    if camera_follow and not window.is_pressed(ti.ui.RMB) and model_moved_this_frame:
        camera.lookat(model_px, model_py, model_pz)

    scene.set_camera(camera)
    scene.ambient_light((0.5, 0.5, 0.5))
    scene.point_light(pos=(1.5, 2.5, 2.0), color=(1.0, 1.0, 1.0))
    scene.mesh(mesh_verts_world, indices=mesh_indices,
               per_vertex_color=mesh_colors, two_sided=True)
    scene.particles(particles, radius=p_radius, per_vertex_color=particle_colors)
    canvas.scene(scene)
    window.show()

    frame_elapsed = time.time() - frame_start
    if frame_elapsed < FRAME_BUDGET:
        time.sleep(FRAME_BUDGET - frame_elapsed)

    now = time.time()
    if now - last_fps_update > 0.5:
        current_fps = 1.0 / max(frame_elapsed, 1e-4)
        fps_history.append(current_fps)
        if len(fps_history) > 20:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history)
        if adaptive_sor_enabled:
            if avg_fps < 20.0 and sor_iters > 8:
                sor_iters = max(8, sor_iters - 2)
            elif avg_fps > 28.0 and sor_iters < sor_iters_base:
                sor_iters = min(sor_iters_base, sor_iters + 1)
        last_fps_update = now