import os
import math
import platform
import time
import numpy as np
import trimesh
import taichi as ti

# 1. Hardware Initialization (Metal on Mac, Vulkan on Windows/Linux)
if platform.system() == "Darwin":
    ti.init(arch=ti.metal)
else:
    ti.init(arch=ti.vulkan)

# ==============================================================================
# PHASE 2: STL IMPORT & PRE-TRANSFORMATION SETTINGS
# ==============================================================================
# Drop any .stl file into your VSCProject folder and put its filename here:
CUSTOM_STL_PATH = "thinblades.stl"

# Default Euler pre-rotation (in degrees) if your CAD software exports Z-up:
PRE_ROT_X = 0.0
PRE_ROT_Y = 0.0
PRE_ROT_Z = 0.0
TARGET_MODEL_SIZE = 0.58  # Automatically scales the longest STL axis to 0.58m

# ==============================================================================
# WIND TUNNEL GRID & GPU FIELDS
# ==============================================================================
# RES_SCALE multiplies the base 128x64x64 grid. Pick a value that keeps NX even:
#   1   = 128x64x64    (0.5M cells)     1.5 = 192x96x96   (1.8M cells)
#   2   = 256x128x128  (4.2M cells)     3   = 384x192x192 (14M cells)
# H shrinks automatically.
RES_SCALE = 1.5
NX, NY, NZ = int(128 * RES_SCALE), int(64 * RES_SCALE), int(64 * RES_SCALE)
assert NX % 2 == 0, "NX must be even (red/black half-grid solver)"

# Pressure solver tuning. Gauss-Seidel needs ~RES_SCALE^2 more sweeps for the same
# accuracy, so we scale with RES_SCALE (linear here as a compromise; raise if the
# flow looks leaky/divergent). Multigrid would replace this entirely.
PRESSURE_CHUNK = 6          # iterations fused into one GPU launch
# Round to a multiple of PRESSURE_CHUNK: 1 -> 12, 1.5 -> 18, 2 -> 24, 3 -> 36
PRESSURE_ITERS = max(PRESSURE_CHUNK, round(12 * RES_SCALE / PRESSURE_CHUNK) * PRESSURE_CHUNK)
PRESSURE_FUSED = True       # set False to fall back to one launch per half-sweep
P_WARM_START = 0.8          # pressure kept between frames (was hard-coded 0.8)

# SDF tuning
SPLAT_MARGIN = 3            # grid cells each triangle's distance splat extends past its bbox
REGION_MARGIN = 6           # SDF rebuild region = object bounding sphere + this many cells
SUBDIVIDE_LONG_EDGES = True # split huge triangles so no GPU thread gets a giant bbox loop
SUBDIVIDE_EDGE_CELLS = 3.0  # target max triangle edge, in grid cells

PROFILE = False             # True: print average ms per stage every 120 frames
H = 1.0 / NY
DOMAIN_X, DOMAIN_Y, DOMAIN_Z = NX * H, NY * H, NZ * H
CX, CY, CZ = 0.65, 0.5 * DOMAIN_Y, 0.5 * DOMAIN_Z

vel = ti.Vector.field(3, dtype=ti.f32, shape=(NX, NY, NZ))
new_vel = ti.Vector.field(3, dtype=ti.f32, shape=(NX, NY, NZ))
p = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
div = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
vort = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))

# Phase 2 SDF Geometry Fields
solid = ti.field(dtype=ti.i32, shape=(NX, NY, NZ))
sdf = ti.field(dtype=ti.f32, shape=(NX, NY, NZ))
sdf_normal = ti.Vector.field(3, dtype=ti.f32, shape=(NX, NY, NZ))

# Triangle Mesh Buffers for Smooth 3D Rendering & GPU Voxelization
MAX_FACES = 8000
# A mesh can have up to 3 vertices per face (open shells / thin blades have far
# more vertices per face than a closed solid), so size the vertex buffers for that.
MAX_VERTS = 3 * MAX_FACES + 1
mesh_verts_base = ti.Vector.field(3, dtype=ti.f32, shape=MAX_VERTS)
mesh_verts_world = ti.Vector.field(3, dtype=ti.f32, shape=MAX_VERTS)
mesh_colors = ti.Vector.field(3, dtype=ti.f32, shape=MAX_VERTS)
mesh_indices = ti.field(dtype=ti.i32, shape=MAX_FACES * 3)

num_verts = ti.field(dtype=ti.i32, shape=())
num_faces = ti.field(dtype=ti.i32, shape=())

# Streamline Tracer Particles (300 Smoke Rakes)
NUM_PARTICLES = 80000
BEAMS_Y = 25
BEAMS_Z = 12
particles = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)
particle_colors = ti.Vector.field(3, dtype=ti.f32, shape=NUM_PARTICLES)


# ==============================================================================
# CAD STL LOADER & SAMPLE GENERATOR (CPU PREPROCESSING)
# ==============================================================================
# Automatically find all .stl files next to this script
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SPHERE_NAME = "[Static] Aero Sphere"  # built-in procedural model (no file needed)

user_stls = sorted(
    f for f in os.listdir(PROJECT_DIR)
    if f.lower().endswith(".stl") and f != "sample_f1_wing.stl"
)
# Make CUSTOM_STL_PATH the model that loads first
if CUSTOM_STL_PATH in user_stls:
    user_stls.remove(CUSTOM_STL_PATH)
    user_stls.insert(0, CUSTOM_STL_PATH)
else:
    print(f"[STL Loader] WARNING: '{CUSTOM_STL_PATH}' not found in {PROJECT_DIR}")
stl_files = user_stls + [SPHERE_NAME]


cached_model_idx = -1
cached_raw_verts = None
cached_raw_faces = None
cached_radius = 0.5  # bounding-sphere radius of the centered mesh (rotation-invariant)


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
    global cached_model_idx, cached_raw_verts, cached_raw_faces, cached_radius

    # Only read from disk & decimate when switching models (NOT when rotating axes)
    if mode_idx != cached_model_idx or cached_raw_verts is None:
        stl_name = stl_files[mode_idx % len(stl_files)]
        print(f"[STL Loader] Loading: {stl_name}")

        if stl_name == SPHERE_NAME:
            mesh = trimesh.creation.icosphere(subdivisions=3)
        else:
            full_path = os.path.join(PROJECT_DIR, stl_name)
            if stl_name == "sample_f1_wing.stl":
                ensure_sample_stl_exists(full_path)
            mesh = trimesh.load_mesh(full_path, force="mesh")

        print(f"[STL Loader]   {len(mesh.vertices)} verts, {len(mesh.faces)} faces")
        if len(mesh.faces) > MAX_FACES:
            try:
                mesh = mesh.simplify_quadric_decimation(face_count=MAX_FACES - 100)
            except Exception as err:
                raise RuntimeError(
                    f"'{stl_name}' has {len(mesh.faces)} faces (limit {MAX_FACES}) and "
                    f"decimation failed: {err}\n"
                    "Fix: pip install fast-simplification   (or reduce the mesh in your CAD tool)"
                ) from err

        v = np.array(mesh.vertices, dtype=np.float32)
        f = np.array(mesh.faces, dtype=np.int32)

        # Center and normalize scale once
        v -= 0.5 * (v.min(axis=0) + v.max(axis=0))
        max_extent = float(np.max(v.max(axis=0) - v.min(axis=0)))
        if max_extent > 1e-6:
            v *= TARGET_MODEL_SIZE / max_extent

        if SUBDIVIDE_LONG_EDGES:
            try:
                v2, f2 = trimesh.remesh.subdivide_to_size(v, f, max_edge=SUBDIVIDE_EDGE_CELLS * H)
                if len(f2) <= MAX_FACES and len(v2) <= MAX_VERTS - 1:
                    print(f"[STL Loader]   subdivided long edges: {len(f)} -> {len(f2)} faces")
                    v = np.asarray(v2, dtype=np.float32)
                    f = np.asarray(f2, dtype=np.int32)
                else:
                    print(f"[STL Loader]   subdivision skipped (would give {len(f2)} faces > MAX_FACES)")
            except Exception as err:
                print(f"[STL Loader]   subdivision skipped: {err}")

        cached_raw_verts = v
        cached_raw_faces = f
        cached_model_idx = mode_idx
        # Every rotation/spin/tilt preserves distance from the center, so this radius
        # bounds the object in all orientations. Used to restrict SDF rebuilds.
        cached_radius = float(np.max(np.linalg.norm(v, axis=1)))
        # New model => radius changed => clear stale solid/sdf cells everywhere.
        reset_geometry_fields()

    # Fast in-memory Euler rotation (Roll, Yaw, Pitch)
    rx, ry, rz = np.radians(rot_x), np.radians(rot_y), np.radians(rot_z)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rot_x_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)

    verts = cached_raw_verts @ rot_x_m.T @ rot_y_m.T @ rot_z_m.T
    faces = cached_raw_faces

    n_v = min(len(verts), MAX_VERTS - 1)
    n_f = min(len(faces), MAX_FACES)
    num_verts[None] = n_v
    num_faces[None] = n_f

    padded_verts = np.full((MAX_VERTS, 3), -100.0, dtype=np.float32)
    padded_verts[:n_v] = verts[:n_v]
    mesh_verts_base.from_numpy(padded_verts)

    padded_indices = np.full(MAX_FACES * 3, MAX_VERTS - 1, dtype=np.int32)
    padded_indices[: n_f * 3] = faces[:n_f].flatten()
    mesh_indices.from_numpy(padded_indices)


# ==============================================================================
# GPU SDF GENERATOR & IMMERSED BOUNDARY KERNELS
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


@ti.kernel
def update_mesh_and_sdf(angle_deg: float, spin_deg: float, omega: float,
                        ilo: int, ihi: int, jlo: int, jhi: int, klo: int, khi: int):
    angle = angle_deg * (math.pi / 180.0)
    cos_a, sin_a = ti.cos(angle), ti.sin(angle)

    spin = spin_deg * (math.pi / 180.0)
    cos_s, sin_s = ti.cos(spin), ti.sin(spin)
    center = ti.Vector([CX, CY, CZ])

    # 1. Spin around X-axis (rotor axis), then tilt by Angle of Attack
    for i in range(MAX_VERTS):
        if i < num_verts[None]:
            v = mesh_verts_base[i]
            # Rotor spin around X-axis
            sx = v[0]
            sy = v[1] * cos_s - v[2] * sin_s
            sz = v[1] * sin_s + v[2] * cos_s
            # Angle of Attack tilt
            rx = sx * cos_a - sy * sin_a
            ry = sx * sin_a + sy * cos_a
            rz = sz
            mesh_verts_world[i] = ti.Vector([rx, ry, rz]) + center
        else:
            mesh_verts_world[i] = ti.Vector([-100.0, -100.0, -100.0])

    # 2. Reset Grid SDF and Parity
    for i, j, k in ti.ndrange((ilo, ihi), (jlo, jhi), (klo, khi)):
        solid[i, j, k] = 0
        sdf[i, j, k] = 10.0

    # 3. Fast Narrow-Band Triangle Splatting & Ray-Parity Voxelization
    for f in range(num_faces[None]):
        a = mesh_verts_world[mesh_indices[f * 3 + 0]]
        b = mesh_verts_world[mesh_indices[f * 3 + 1]]
        c = mesh_verts_world[mesh_indices[f * 3 + 2]]

        min_b = ti.min(ti.min(a, b), c)
        max_b = ti.max(ti.max(a, b), c)

        # Narrow-band distance splat (expanded by 2 grid cells)
        i0 = ti.max(int(min_b[0] / H) - SPLAT_MARGIN, 0)
        i1 = ti.min(int(max_b[0] / H) + SPLAT_MARGIN + 1, NX)
        j0 = ti.max(int(min_b[1] / H) - SPLAT_MARGIN, 0)
        j1 = ti.min(int(max_b[1] / H) + SPLAT_MARGIN + 1, NY)
        k0 = ti.max(int(min_b[2] / H) - SPLAT_MARGIN, 0)
        k1 = ti.min(int(max_b[2] / H) + SPLAT_MARGIN + 1, NZ)

        for i, j, k in ti.ndrange((i0, i1), (j0, j1), (k0, k1)):
            cell_p = ti.Vector([(i + 0.5) * H, (j + 0.5) * H, (k + 0.5) * H])
            d = point_triangle_distance(cell_p, a, b, c)
            ti.atomic_min(sdf[i, j, k], d)

# 4. Solid Boundary Shell with Moving-Blade Velocity (v = omega x r)
    for i, j, k in ti.ndrange((ilo, ihi), (jlo, jhi), (klo, khi)):
        if sdf[i, j, k] < 0.85 * H:
            solid[i, j, k] = 1
            ry = (j + 0.5) * H - CY
            rz = (k + 0.5) * H - CZ
            # Tangential velocity from blade rotation around X-axis
            vel[i, j, k] = ti.Vector([0.0, -omega * rz, omega * ry])

    # 5. Compute Smooth Surface Normals from SDF Gradient
    for i, j, k in ti.ndrange(
        (ti.max(ilo, 1), ti.min(ihi, NX - 1)),
        (ti.max(jlo, 1), ti.min(jhi, NY - 1)),
        (ti.max(klo, 1), ti.min(khi, NZ - 1)),
    ):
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
def reset_geometry_fields():
    """Full-grid clear. Region-limited rebuilds assume everything outside is already clear."""
    for i, j, k in solid:
        solid[i, j, k] = 0
        sdf[i, j, k] = 10.0
        sdf_normal[i, j, k] = ti.Vector([0.0, 1.0, 0.0])


# ==============================================================================
# SCIENTIFIC COLORMAPS & INTERPOLATION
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
def sample_vel(pos):
    gx = ti.min(ti.max(pos[0] / H - 0.5, 0.0), float(NX - 1.001))
    gy = ti.min(ti.max(pos[1] / H - 0.5, 0.0), float(NY - 1.001))
    gz = ti.min(ti.max(pos[2] / H - 0.5, 0.0), float(NZ - 1.001))
    i0, j0, k0 = int(gx), int(gy), int(gz)
    i1, j1, k1 = ti.min(i0 + 1, NX - 1), ti.min(j0 + 1, NY - 1), ti.min(k0 + 1, NZ - 1)
    fx, fy, fz = gx - i0, gy - j0, gz - k0

    c00 = vel[i0, j0, k0] * (1 - fx) + vel[i1, j0, k0] * fx
    c10 = vel[i0, j1, k0] * (1 - fx) + vel[i1, j1, k0] * fx
    c01 = vel[i0, j0, k1] * (1 - fx) + vel[i1, j0, k1] * fx
    c11 = vel[i0, j1, k1] * (1 - fx) + vel[i1, j1, k1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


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
# FLUID SOLVER & SURFACE PRESSURE KERNELS
# ==============================================================================
@ti.kernel
def init_tunnel(inlet_speed: float):
    for i, j, k in vel:
        vel[i, j, k] = ti.Vector([inlet_speed, 0.0, 0.0])
        p[i, j, k] = 0.0
        vort[i, j, k] = 0.0

    for idx in particles:
        beam_y = 0.10 + (idx % BEAMS_Y) * (0.80 / (BEAMS_Y - 1))
        beam_z = 0.15 + ((idx // BEAMS_Y) % BEAMS_Z) * (0.70 / (BEAMS_Z - 1))
        particles[idx] = ti.Vector(
            [
                ti.random() * DOMAIN_X,
                (beam_y + (ti.random() - 0.5) * 0.005) * DOMAIN_Y,
                (beam_z + (ti.random() - 0.5) * 0.005) * DOMAIN_Z,
            ]
        )


@ti.kernel
def advect_and_boundaries(dt: float, inlet_speed: float):
    for i, j, k in vel:
        if solid[i, j, k] == 1:
            new_vel[i, j, k] = vel[i, j, k]
        elif i <= 1:
            new_vel[i, j, k] = ti.Vector([inlet_speed, 0.0, 0.0])
        elif i >= NX - 2 or j == 0 or j == NY - 1 or k == 0 or k == NZ - 1:
            v = vel[ti.min(i, NX - 3), ti.min(ti.max(j, 1), NY - 2), ti.min(ti.max(k, 1), NZ - 2)]
            if j == 0 or j == NY - 1:
                v[1] = 0.0
            if k == 0 or k == NZ - 1:
                v[2] = 0.0
            new_vel[i, j, k] = v
        else:
            pos = ti.Vector([(i + 0.5) * H, (j + 0.5) * H, (k + 0.5) * H])
            back_pos = pos - vel[i, j, k] * dt
            v_adv = sample_vel(back_pos)
            # Smooth SDF wall-tangent slip condition near boundary
            if 0.0 < sdf[i, j, k] < 1.2 * H:
                n = sdf_normal[i, j, k]
                vn = v_adv.dot(n)
                if vn < 0.0:
                    v_adv -= vn * n
            new_vel[i, j, k] = v_adv

    for i, j, k in vel:
        vel[i, j, k] = new_vel[i, j, k]


@ti.kernel
def compute_divergence():
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if solid[i, j, k] == 0:
            du = vel[i + 1, j, k][0] - vel[i - 1, j, k][0]
            dv = vel[i, j + 1, k][1] - vel[i, j - 1, k][1]
            dw = vel[i, j, k + 1][2] - vel[i, j, k - 1][2]
            div[i, j, k] = -0.5 * H * (du + dv + dw)
            p[i, j, k] *= P_WARM_START
        else:
            div[i, j, k] = 0.0
            p[i, j, k] = 0.0


@ti.func
def rb_update(i: int, j: int, k: int):
    if solid[i, j, k] == 0:
        p_sum = (
            p[i + 1, j, k]
            + p[i - 1, j, k]
            + p[i, j + 1, k]
            + p[i, j - 1, k]
            + p[i, j, k + 1]
            + p[i, j, k - 1]
        )
        p[i, j, k] = (div[i, j, k] + p_sum) / 6.0


@ti.kernel
def solve_pressure_rb(parity: int):
    # Half-grid launch: only cells with (i+j+k)%2 == parity get a thread.
    for ii, j, k in ti.ndrange(NX // 2, (1, NY - 1), (1, NZ - 1)):
        i = 2 * ii + (j + k + parity) % 2
        if 1 <= i < NX - 1:
            rb_update(i, j, k)


@ti.kernel
def solve_pressure_chunk():
    # PRESSURE_CHUNK full red/black iterations in ONE launch (static unroll).
    for _ in ti.static(range(PRESSURE_CHUNK)):
        for ii, j, k in ti.ndrange(NX // 2, (1, NY - 1), (1, NZ - 1)):
            i = 2 * ii + (j + k) % 2
            if 1 <= i < NX - 1:
                rb_update(i, j, k)
        for ii, j, k in ti.ndrange(NX // 2, (1, NY - 1), (1, NZ - 1)):
            i = 2 * ii + (j + k + 1) % 2
            if 1 <= i < NX - 1:
                rb_update(i, j, k)


def pressure_solve():
    if PRESSURE_FUSED:
        for _ in range(PRESSURE_ITERS // PRESSURE_CHUNK):
            solve_pressure_chunk()
    else:
        for _ in range(PRESSURE_ITERS):
            solve_pressure_rb(0)
            solve_pressure_rb(1)


@ti.kernel
def project_velocity():
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if solid[i, j, k] == 0:
            grad_p = ti.Vector(
                [
                    (p[i + 1, j, k] - p[i - 1, j, k]) / (2.0 * H),
                    (p[i, j + 1, k] - p[i, j - 1, k]) / (2.0 * H),
                    (p[i, j, k + 1] - p[i, j, k - 1]) / (2.0 * H),
                ]
            )
            vel[i, j, k] -= grad_p
        else:
            pass  # Solid cells retain their velocity (e.g., moving blades)


@ti.kernel
def compute_vorticity():
    for i, j, k in ti.ndrange((1, NX - 1), (1, NY - 1), (1, NZ - 1)):
        if solid[i, j, k] == 0:
            dw_dy = (vel[i, j + 1, k][2] - vel[i, j - 1, k][2]) / (2.0 * H)
            dv_dz = (vel[i, j, k + 1][1] - vel[i, j, k - 1][1]) / (2.0 * H)
            du_dz = (vel[i, j, k + 1][0] - vel[i, j, k - 1][0]) / (2.0 * H)
            dw_dx = (vel[i + 1, j, k][2] - vel[i - 1, j, k][2]) / (2.0 * H)
            dv_dx = (vel[i + 1, j, k][1] - vel[i - 1, j, k][1]) / (2.0 * H)
            du_dy = (vel[i, j + 1, k][0] - vel[i, j - 1, k][0]) / (2.0 * H)
            wx, wy, wz = dw_dy - dv_dz, du_dz - dw_dx, dv_dx - du_dy
            vort[i, j, k] = ti.sqrt(wx * wx + wy * wy + wz * wz)
        else:
            vort[i, j, k] = 0.0


@ti.kernel
def update_mesh_surface_pressure(p_scale: float):
    """Samples pressure along SDF surface normals to color the smooth 3D CAD mesh."""
    for idx in range(num_verts[None]):
        pos = mesh_verts_world[idx]
        gi = ti.min(ti.max(int(pos[0] / H), 1), NX - 2)
        gj = ti.min(ti.max(int(pos[1] / H), 1), NY - 2)
        gk = ti.min(ti.max(int(pos[2] / H), 1), NZ - 2)
        n = sdf_normal[gi, gj, gk]
        probe_pos = pos + n * (1.4 * H)
        p_val = sample_scalar(p, probe_pos)
        mesh_colors[idx] = pressure_to_color(p_val, p_scale)

is_rotor_mode = False  # False = Static Object (0 rad/s), True = Spinning Turbo Rotor
spin_speed = 8.0   # Angular velocity (rad/s) used only while is_rotor_mode is True
spin_angle = 0.0   # Current blade rotation angle (degrees)


def region_bounds():
    """Grid index box around the object's bounding sphere (valid for any rotation)."""
    r = cached_radius + REGION_MARGIN * H

    def lo(c, n):
        return max(int((c - r) / H), 0)

    def hi(c, n):
        return min(int((c + r) / H) + 1, n)

    return lo(CX, NX), hi(CX, NX), lo(CY, NY), hi(CY, NY), lo(CZ, NZ), hi(CZ, NZ)


def refresh_geometry():
    """Rebuild mesh + SDF. Surface velocity is zero unless rotor mode is on."""
    omega = spin_speed if is_rotor_mode else 0.0
    update_mesh_and_sdf(aoa_deg, spin_angle, omega, *region_bounds())


_stage_ms = {}
_frame_count = 0


def stage(label, fn, *args):
    """Run fn(*args); when PROFILE is on, time it with a GPU sync on each side."""
    if not PROFILE:
        fn(*args)
        return
    ti.sync()
    t0 = time.perf_counter()
    fn(*args)
    ti.sync()
    _stage_ms[label] = _stage_ms.get(label, 0.0) + (time.perf_counter() - t0) * 1e3


@ti.kernel
def step_particles(dt: float, inlet_speed: float, mode: int, p_scale: float):
    for idx in particles:
        pos = particles[idx]
        v = sample_vel(pos)
        mid_pos = pos + 0.5 * dt * v
        v_mid = sample_vel(mid_pos)
        pos += dt * v_mid

        # Smooth SDF normal push-out (replaces blocky voxel ejection)
        gi, gj, gk = int(pos[0] / H), int(pos[1] / H), int(pos[2] / H)
        if 0 <= gi < NX and 0 <= gj < NY and 0 <= gk < NZ:
            d = sdf[gi, gj, gk]
            if d < 0.6 * H:
                pos += sdf_normal[gi, gj, gk] * (0.8 * H - d)

        if (
            pos[0] >= DOMAIN_X - 2 * H
            or pos[0] <= 0.0
            or pos[1] <= H
            or pos[1] >= DOMAIN_Y - H
            or pos[2] <= H
            or pos[2] >= DOMAIN_Z - H
        ):
            beam_y = 0.10 + (idx % BEAMS_Y) * (0.80 / (BEAMS_Y - 1))
            beam_z = 0.15 + ((idx // BEAMS_Y) % BEAMS_Z) * (0.70 / (BEAMS_Z - 1))
            pos = ti.Vector(
                [
                    0.02 + ti.random() * 0.03,
                    (beam_y + (ti.random() - 0.5) * 0.005) * DOMAIN_Y,
                    (beam_z + (ti.random() - 0.5) * 0.005) * DOMAIN_Z,
                ]
            )
            v_mid = ti.Vector([inlet_speed, 0.0, 0.0])

        particles[idx] = pos

        if mode == 0:
            particle_colors[idx] = velocity_to_color(v_mid.norm(), inlet_speed)
        elif mode == 1:
            p_val = sample_scalar(p, pos)
            particle_colors[idx] = pressure_to_color(p_val, p_scale)
        else:
            vort_val = sample_scalar(vort, pos)
            particle_colors[idx] = vorticity_to_color(vort_val, inlet_speed * 12.0)


# ==============================================================================
# MAIN LOOP & UI CONTROLS
# ==============================================================================
current_shape = 0
inlet_speed = 2.2
aoa_deg = 10.0
p_radius = 0.0014
view_mode = 0
rot_x, rot_y, rot_z = PRE_ROT_X, PRE_ROT_Y, PRE_ROT_Z

mode_labels = ["Velocity", "Pressure (Cp)", "Vorticity (Curl)"]
shape_names = stl_files

cam_presets = {
    "1": ("Side (Profile)", (CX, CY, CZ + 1.85)),
    "2": ("Front (Inlet)", (CX - 1.85, CY, CZ)),
    "3": ("Back (Wake)", (CX + 1.85, CY, CZ)),
    "4": ("Top (Planform)", (CX, CY + 1.85, CZ + 0.001)),
    "5": ("Dimetric 3D", (CX + 1.05, CY + 0.65, CZ + 1.45)),
}

init_tunnel(inlet_speed)  # must run BEFORE the geometry: it overwrites vel everywhere
load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)  # also clears geometry fields
refresh_geometry()

window = ti.ui.Window("3D Wind Tunnel - Taichi CFD (Phase 2: STL & SDF)", (1280, 720), vsync=True)
canvas = window.get_canvas()
canvas.set_background_color((1.0, 1.0, 1.0))
scene = window.get_scene()
camera = ti.ui.Camera()
camera.position(*cam_presets["5"][1])
camera.lookat(CX, CY, CZ)

while window.running:
    for e in window.get_events(ti.ui.PRESS):
        if e.key in cam_presets:
            camera.position(*cam_presets[e.key][1])
            camera.lookat(CX, CY, CZ)
        elif e.key in ["v", "V"]:
            view_mode = (view_mode + 1) % 3

    p_scale = 0.5 * (inlet_speed ** 2) * 0.45

    with window.GUI.sub_window("Phase 2: STL & Wind Tunnel Controls", 0.02, 0.02, 0.33, 0.52) as gui:
        inlet_speed = gui.slider_float("Wind Speed (m/s)", inlet_speed, 0.5, 4.0)
        new_aoa = gui.slider_float("Angle of Attack", aoa_deg, -25.0, 25.0)
        mode_str = "SPINNING ROTOR" if is_rotor_mode else "STATIC OBJECT"
        gui.text(f"Physics Mode: {mode_str}")
        if gui.button("Toggle Static / Spinning Rotor"):
            is_rotor_mode = not is_rotor_mode
            if not is_rotor_mode:
                spin_angle = 0.0
            refresh_geometry()

        if is_rotor_mode:
            spin_speed = gui.slider_float("Rotor Spin (rad/s)", spin_speed, -20.0, 20.0)
        else:
            gui.text("Rotor Spin: Locked (Static 0 rad/s)")
        p_radius = gui.slider_float("Particle Radius", p_radius, 0.0005, 0.0035)
        gui.text(f"Active Mesh: {shape_names[current_shape]}")
        if gui.button("Switch CAD Model"):
            current_shape = (current_shape + 1) % len(stl_files)
            load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)
            refresh_geometry()

        gui.text("Pre-Rotate STL Orientation:")
        if gui.button("Rotate X +90 deg (Roll)"):
            rot_x = (rot_x + 90.0) % 360.0
            load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)
            refresh_geometry()
        if gui.button("Rotate Y +90 deg (Yaw)"):
            rot_y = (rot_y + 90.0) % 360.0
            load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)
            refresh_geometry()
        if gui.button("Rotate Z +90 deg (Pitch)"):
            rot_z = (rot_z + 90.0) % 360.0
            load_and_normalize_mesh(current_shape, rot_x, rot_y, rot_z)
            refresh_geometry()

        if abs(new_aoa - aoa_deg) > 0.1:
            aoa_deg = new_aoa
            refresh_geometry()

        gui.text("--------------------------------------")
        gui.text(f"Particle Mode [Key V]: {mode_labels[view_mode]}")
        if gui.button("Toggle Mode (Speed / Press / Vort)"):
            view_mode = (view_mode + 1) % 3

        gui.text("Camera Presets [Keys 1-5]:")
        for key in ["1", "2", "3", "4", "5"]:
            if gui.button(f"[{key}] {cam_presets[key][0]}"):
                camera.position(*cam_presets[key][1])
                camera.lookat(CX, CY, CZ)

    dt = 0.008
    if is_rotor_mode and abs(spin_speed) > 0.05:
        spin_angle = (spin_angle + math.degrees(spin_speed * dt)) % 360.0
        stage("geometry", refresh_geometry)
    stage("advect", advect_and_boundaries, dt, inlet_speed)
    stage("divergence", compute_divergence)
    stage("pressure", pressure_solve)
    stage("project", project_velocity)

    if view_mode == 2:
        stage("vorticity", compute_vorticity)

    stage("surface_p", update_mesh_surface_pressure, p_scale)
    stage("particles", step_particles, dt, inlet_speed, view_mode, p_scale)

    if PROFILE:
        _frame_count += 1
        if _frame_count % 120 == 0:
            parts = ", ".join(f"{k} {v / 120:.2f}" for k, v in _stage_ms.items())
            print(f"[profile] avg ms/frame ({NX}x{NY}x{NZ}): {parts}")
            _stage_ms.clear()

    camera.track_user_inputs(window, movement_speed=0.03, hold_key=ti.ui.RMB)
    scene.set_camera(camera)
    scene.ambient_light((0.5, 0.5, 0.5))
    scene.point_light(pos=(1.5, 2.5, 2.0), color=(1.0, 1.0, 1.0))

    # Render Smooth 3D CAD Triangle Mesh with Per-Vertex Cp Heatmap
    scene.mesh(mesh_verts_world, indices=mesh_indices, per_vertex_color=mesh_colors, two_sided=True)
    # Render 80,000 Streamline Particles
    scene.particles(particles, radius=p_radius, per_vertex_color=particle_colors)

    canvas.scene(scene)
    window.show()