<div align="center">

# Cable Routing with Discrete Elastic Rods

*Physically-based simulation of robotic cable routing, frictional contact, plastic bending, and self-contact.*

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![CMake](https://img.shields.io/badge/CMake-3.25%2B-064F8C?logo=cmake&logoColor=white)](CMakePresets.json)
[![Blender](https://img.shields.io/badge/Rendering-Blender-E87D0D?logo=blender&logoColor=white)](blender/render_cable.py)
[![ETH Zürich](https://img.shields.io/badge/ETH%20Z%C3%BCrich-PBS%20Group%20N-1F407A)](docs/Project_Plan_Cable_Routing.pdf)

<br>

<img src="docs/media/harness.gif" alt="Three cables routed through pegs and a clip, showing elastic, semi-plastic, and plastic behavior" width="88%">

*Three cables are routed around the same pegs and pressed into a clip. Once the fixtures retract, the elastic cable (blue) springs back straight, the semi-plastic one (orange) keeps about half its bend, and the plastic one (green) holds its shape ([video](output/renders/videos/harness.mp4)).*

</div>

---

## Demos

All previews below are rendered from exported simulation frames in Blender.

### Robotic Routing

| ![Franka Panda pick-and-route](docs/media/franka.gif) | ![Dual-arm hand-over](docs/media/handover.gif) |
| :---: | :---: |
| **Single-Arm Routing** ([video](output/renders/videos/franka.mp4))<br>One arm picks up the cable, threads it around the pegs, presses it into the clip, and retracts. | **Two-Arm Hand-Over** ([video](output/renders/videos/handover.mp4))<br>Two arms split the job. The first threads two pegs, hands the cable to the second, and pulls back. |

### Self-Contact & Twist

| ![Overhand knot tightening](docs/media/knot.gif) | ![Twist buckling loop](docs/media/twist_loop.gif) |
| :---: | :---: |
| **Overhand Knot** ([video](output/renders/videos/knot.mp4))<br>Pulling both ends tightens the knot. Self-contact stops the cable from passing through itself. | **Twist Buckling** ([video](output/renders/videos/twist_loop.mp4))<br>Twisting a slack cable makes it buckle into a loop. The white stripe makes the twist along the cable visible. |

### Ring Clip Friction

A cable hangs unevenly through a ring and is released:

| ![Ring clip holds with high friction](docs/media/ring_hold.gif) | ![Ring clip slips with low friction](docs/media/ring_slip.gif) |
| :---: | :---: |
| **High Friction ($\mu = 0.50$)** ([video](output/renders/videos/ring_hold.mp4))<br>Friction holds the cable in place after release. | **Low Friction ($\mu = 0.10$)** ([video](output/renders/videos/ring_slip.mp4))<br>The heavier side pulls the cable out of the ring. |

The interactive viewer also includes single-peg routing, a cantilever beam, and a hanging cable.

---

## How It Works

The cable is modeled as a **Discrete Elastic Rod** (Bergou et al., 2008 & 2010): a chain of $N$ nodes where each node stores a position $\mathbf{x}_i \in \mathbb{R}^3$ and an edge twist angle $\theta_i$ relative to a time-parallel reference frame.

### Elastic Energy

Three potentials penalize stretching, bending, and twisting (differentiated automatically with TinyAD):

$$E_{\text{stretch}} = \frac{1}{2} E A \sum_{e=0}^{N-2} \left(\frac{\|\mathbf{e}_e\|}{\bar{\ell}_e} - 1\right)^2 \bar{\ell}_e$$

$$E_{\text{bend}} = \sum_{i=1}^{N-2} \frac{B}{4 \bar{\ell}_i} \sum_{j \in \{i-1,\, i\}} \left\|\boldsymbol{\omega}_i^j - \bar{\boldsymbol{\kappa}}_i\right\|^2, \qquad E_{\text{twist}} = \sum_{i=1}^{N-2} \frac{\beta}{2 \bar{\ell}_i} \left(\theta_i - \theta_{i-1} + m_i^{\text{ref}}\right)^2$$

Here $\bar{\ell}_e$ and $\bar{\ell}_i$ are rest edge and node lengths, $\boldsymbol{\omega}_i^j$ is the discrete material curvature, $\bar{\boldsymbol{\kappa}}_i$ is the plastic rest curvature, and $m_i^{\text{ref}}$ is the unwrapped reference twist.

### Implicit Time Stepping

Each step $h$ minimizes the implicit Euler incremental potential using Newton's method:

$$\Phi(\mathbf{q}) = \frac{1}{2h^2} (\mathbf{q} - \hat{\mathbf{q}})^\top \mathbf{M} (\mathbf{q} - \hat{\mathbf{q}}) - \mathbf{f}_g^\top \mathbf{q} + E_{\text{elastic}}(\mathbf{q}) + E_{\text{contact}}(\mathbf{q}) + D_{\text{friction}}(\mathbf{q}), \qquad \hat{\mathbf{q}} = \mathbf{q}^k + h \mathbf{v}^k$$

Step lengths are capped by collision checks so the cable cannot tunnel through pegs, clip walls, rings, or itself.

### Contact, Friction & Plasticity

- **Contact:** Quadratic penalties keep the cable out of pegs, U-clips, rings, the board, and itself.
- **Friction:** Regularized Coulomb friction uses lagged normal forces $\lambda_c$ from the start of the step:
  $$D_{\text{friction}}(\mathbf{q}) = \sum_c \mu \lambda_c \left(\sqrt{\|\Delta \mathbf{p}_{c,\perp}\|^2 + \varepsilon_u^2} - \varepsilon_u\right)$$
- **Plasticity:** When elastic curvature $\|\boldsymbol{\delta}_i\| / \bar{\ell}_i = \|\boldsymbol{\kappa}_i - \bar{\boldsymbol{\kappa}}_i\| / \bar{\ell}_i$ exceeds a yield threshold $\kappa_y$, the rest curvature relaxes exponentially toward the current shape:
  $$\bar{\boldsymbol{\kappa}}_i \leftarrow \bar{\boldsymbol{\kappa}}_i + \left(1 - e^{-\gamma h}\right) \left(\|\boldsymbol{\delta}_i\| - \kappa_y \bar{\ell}_i\right) \frac{\boldsymbol{\delta}_i}{\|\boldsymbol{\delta}_i\|}$$

---

## Architecture

```mermaid
flowchart LR
    Core["Physics Core\n(src/core)"] --> Scenes["Scenes & Routing\n(src/scenes)"]
    Scenes --> Viewer["Interactive Viewer\n(src/viewer)"]
    Scenes --> Export["Scene Exporter\n(tools/export_scene.cpp)"]
    Export --> Blender["Blender Renderer\n(blender/render_cable.py)"]
```

```text
cable-routing-der/
├── src/
│   ├── core/              # Rod state, frames, elastic energies, contact, friction, plasticity, solver
│   ├── scenes/            # Routing paths, Franka IK, and scene setups
│   └── viewer/            # Interactive Polyscope viewer
├── tools/                 # Headless exporter for Blender
├── blender/               # Blender rendering scripts and Franka asset fetcher
├── output/renders/videos/ # Rendered demo videos
├── docs/                  # Project plan and README media
├── cmake/                 # Dependency setup (Eigen, GLFW, Polyscope, TinyAD)
└── CMakeLists.txt
```

---

## Quick Start

```bash
cmake --preset release
cmake --build --preset release -j
./build/cable_sim
```

Open the **Simulation** panel on the right to pick a scene, press **Play**, or adjust stiffness, friction, and plasticity.

### Rendering with Blender

```bash
./blender/render_all.sh stills          # hero stills -> output/renders/stills/
./blender/render_all.sh video harness   # video -> output/renders/videos/harness.mp4
```

Available scenes for `video`: `harness`, `handover`, `franka`, `knot`, `knot_no_self`, `twist_loop`, `ring_hold`, `ring_slip`.

---

## Team & References

Built by **Rayane Charif Chefchaouni**, **Baudoin Coispeau**, and **Darius Foodeei** (Group N) for *Physically-Based Simulation in Computer Graphics* at ETH Zürich ([project plan](docs/Project_Plan_Cable_Routing.pdf)).

1. M. Bergou, M. Wardetzky, S. Robinson, B. Audoly, E. Grinspun. *Discrete Elastic Rods.* SIGGRAPH 2008.
2. M. Bergou, B. Audoly, E. Vouga, M. Wardetzky, E. Grinspun. *Discrete Viscous Threads.* SIGGRAPH 2010.
3. J. Spillmann, M. Teschner. *CoRdE: Cosserat Rod Elements.* SCA 2007.
4. F. Bertails et al. *Super-Helices for Predicting the Dynamics of Natural Hair.* SIGGRAPH 2006.
5. N. Umetani, R. Schmidt, J. Stam. *Position-Based Elastic Rods.* SCA 2014.

---

## AI Usage

- **Code:** Project scaffolding, porting formulas from research papers into the codebase, accelerating C++ development and debugging, and general code review.
- **Scene:** Setting up the board, pegs, and U-clips in the viewer.
- **Rendering:** Porting the rendering pipeline to Blender and setting up the Franka arm visualization (IK remapping was implemented entirely by us).
- **Presentation:** Capturing videos automatically and generating the final slide layout with Claude (slides were written mainly by hand).
