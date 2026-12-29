# 3D Real-Time Wind Tunnel CFD

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Taichi](https://img.shields.io/badge/Powered%20by-Taichi%20Lang-green)
![Backends](https://img.shields.io/badge/GPU-Vulkan%20%7C%20Metal%20%7C%20CUDA-orange)
![Platform](https://img.shields.io/badge/OS-Windows%20%7C%20Ubuntu%20%7C%20macOS-lightgrey)

A real-time, GPU-accelerated 3D Eulerian Computational Fluid Dynamics (CFD) wind tunnel simulator built with Python and **Taichi Lang**. Drop in your own `.stl` CAD models to visualize airflow, pressure distribution, wake vorticity, rotor dynamics, and thermal heat transfer interactively.

---

##  Features

* **3D Eulerian Fluid Solver:** BFECC advection, Smagorinsky LES turbulence, vorticity confinement, and Red-Black SOR pressure projection.
* **Custom STL Import & Auto-Decimation:** Automatically loads `.stl` files from the project folder, normalizes scale, and compresses high-poly CAD meshes down to the solver limit via quadric decimation (with voxel fallback).
* **6-DOF Pose & Dynamic Scaling:** Move (`X/Y/Z`), rotate (Roll/Pitch/Yaw), and resize (`0.15x`–`2.50x`) models in real time.
* **Multi-Axis Rotor Spin:** Toggle between static objects and spinning rotors along the **X**, **Y**, or **Z** axis with visual spin boost and dynamic SDF updates.
* **Thermal & Conjugate Heat Transfer (CHT):** Simulates thermal diffusion, Boussinesq buoyancy, and solid-to-fluid wall heat coupling.
* **Multiple Visualization Modes:** Switch live between **Velocity**, **Pressure ($C_p$)**, **Vorticity ($\Vert\nabla \times \vec{u}\Vert$)**, and **Temperature ($K$)** on both smoke particles and the model surface.
* **Cross-Platform GPU Acceleration:** Uses **Metal** on macOS and **Vulkan** on Windows and Linux.

---

##  Requirements

* **Python:** `3.10`, `3.11`, or `3.12` (*Python 3.11 is recommended; Taichi does not provide pre-built wheels for Python 3.13+*)
* **GPU:** Vulkan 1.2+ capable GPU (NVIDIA, AMD, Intel) or Apple Silicon (M1/M2/M3/M4)
* **RAM:** 8 GB minimum (16 GB+ recommended for larger grids)

---

##  Installation

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

---

### 2. Platform Setup

<details>
<summary><b> Windows 10 / 11</b></summary>

1. Update your GPU drivers (**NVIDIA App**, **AMD Software: Adrenalin Edition**, or **Intel Graphics Command Center**).
2. Verify Vulkan is active:
   ```powershell
   vulkaninfo --summary
   ```
3. Install Python 3.11 (if you don't already have 3.10–3.12):
   ```powershell
   winget install -e --id Python.Python.3.11
   ```
4. Restart your terminal, create a virtual environment, and install dependencies:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install taichi trimesh numpy fast-simplification scipy
   ```
   *(If PowerShell blocks script activation, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*
</details>

<details>
<summary><b> Ubuntu (Linux)</b></summary>

1. Install Vulkan and X11 windowing dependencies:
   ```bash
   sudo apt update
   sudo apt install -y libvulkan1 vulkan-tools mesa-vulkan-drivers \
     libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl1
   ```
   * **NVIDIA Users:** Ensure proprietary drivers are installed (`sudo ubuntu-drivers autoinstall`) and reboot.
2. Create a virtual environment and install dependencies:
   ```bash
   sudo apt install -y python3-venv python3-pip
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install taichi trimesh numpy fast-simplification scipy
   ```
   *(On Ubuntu 24.04+ if you need Python 3.11, install it via `ppa:deadsnakes/ppa`.)*
</details>

<details>
<summary><b> macOS (Apple Silicon / Intel)</b></summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install taichi trimesh numpy fast-simplification scipy
```
</details>

---

##  Usage

1. Place your `.stl` CAD models (e.g., `thinblades.stl`) in the same directory as the script. *(If no custom `.stl` is found, a fallback `sample_f1_wing.stl` is generated automatically.)*
2. With your virtual environment activated, run:
   ```bash
   python DynamicCFDverF.py
   ```

---

##  Controls

| Input | Action |
| :--- | :--- |
| **RMB (Hold + Drag)** | Orbit / rotate the 3D camera |
| **RMB + `W`/`A`/`S`/`D`/`Q`/`E`** | Fly camera through the wind tunnel |
| **`V`** | Cycle visualization mode (*Velocity → Pressure → Vorticity → Temperature*) |
| **`1` – `6`** | Camera presets (*Side, Front, Back, Top, Dimetric 3D, Far Overview*) |

### GUI Panel Options
* **Model Scale & Position:** Scale (`0.15x`–`2.50x`), X/Y/Z translation, and Roll/Pitch/Yaw sliders.
* **Rotor & Spin Axis:** Toggle static/spinning mode, adjust angular velocity, cycle spin axis (**X / Y / Z**), and tune visual spin boost.
* **Thermal / CHT:** Adjust $T_{\text{inlet}}$, $T_{\text{blade}}$, Prandtl number ($\text{Pr}$), Boussinesq buoyancy ($g_{\text{eff}}$), and solid conductivity factor.
* **Mesh Tools:** Switch between `.stl` files in the folder and apply $+90^\circ$ CAD pre-rotations.

---

##  Performance Tuning

Adjust the constants near the top of `DynamicCFDverF.py` to match your GPU:

| Parameter | Entry / Integrated (4 GB) | Mid-Range (8 GB VRAM) | High-End (12–24 GB VRAM) |
| :--- | :---: | :---: | :---: |
| `NX, NY, NZ` | `128, 64, 64` | `256, 128, 128` | `320, 160, 160` |
| `NUM_PARTICLES` | `100000` | `250000` – `350000` | `450000`+ |
| `p_radius` | `0.0022` | `0.0014` | `0.0011` |
| `MAX_FACES` | `8000` | `8000` – `25000` | `50000` |
| `SDF_REBUILD_INTERVAL` | `4` | `1` – `2` | `1` |

--

##  Troubleshooting

| Issue | Solution |
| :--- | :--- |
|There will be some bugs which the simulation stop showing the particle entirely |
| `'pip' is not recognized` (Windows) | Use `py -3.11 -m pip install ...` or activate `.venv`. |
| `No matching distribution found for taichi` | You are likely on Python 3.13+. Use Python **3.10, 3.11, or 3.12**. |
| `Vulkan must be available for GGUI` (Ubuntu) | Install `libvulkan1`, `mesa-vulkan-drivers`, and `vulkan-tools` (or proprietary NVIDIA drivers). |
| Wayland window error (Ubuntu) | Launch via XWayland: `GDK_BACKEND=x11 WAYLAND_DISPLAY="" python DynamicCFDverF.py`. |
| High-poly `.stl` fails to load | Install `fast-simplification` and `scipy`, or increase `MAX_FACES` in the script. |
