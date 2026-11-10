# Cable Routing with Discrete Elastic Rods

Physically-Based Simulation in Computer Graphics (ETH Zürich, HS2026) — course project, Group N.

Rayane Charif Chefchaouni, Baudoin Coispeau, Darius Foodeei

Robot grippers route a flexible cable through pegs and clips, as in wire-harness assembly.
The cable is a Discrete Elastic Rod (stretch, bend, twist) with time-parallel reference
frames, integrated with implicit Euler solved by Newton's method. Contact with pegs is a
penalty energy, friction is regularized Coulomb, and plasticity lets the rest curvature
follow the bend past a yield limit.

- Project plan: [docs/Project_Plan_Cable_Routing.pdf](docs/Project_Plan_Cable_Routing.pdf)
- Method primer (theory + 2D prototype): https://claude.ai/artifact/Kc7dxZqJPdiFS6Ctx9ZAKV

## Build

Requirements: a C++20 compiler, CMake ≥ 3.25, and network access for the first configure
(Eigen, GLFW, Polyscope and TinyAD are downloaded automatically). Same system packages as
the course exercises.

```bash
cmake --preset release
cmake --build --preset release
./build/cable_sim
```

Run the tests:

```bash
ctest --preset release
```

Presets: `release` (`build/`), `relwithdebinfo` (`build-relwithdebinfo/`), `debug` (`build-debug/`).

## Layout

```
cable-project/
├─ CMakeLists.txt         cable_core library, cable_sim viewer, one executable per test
├─ cmake/                 dependency fetching (Eigen, GLFW, Polyscope, TinyAD)
├─ src/
│  ├─ main.cpp            viewer entry point (Polyscope)
│  └─ Types.h             Eigen aliases, state layout
├─ tests/                 each .cpp becomes a test executable (return 0 = pass)
└─ docs/                  project plan
```

Planned modules in `src/` (added as we go):

| File | Role |
|---|---|
| `Rod.h/.cpp` | state q, v; rest lengths, rest curvature; reference frames |
| `Frames.h` | parallel transport, reference twist, material frames (templated for TinyAD) |
| `RodEnergy.h/.cpp` | TinyAD elements: stretch, bend + twist |
| `Contact.h/.cpp` | peg and clip distance functions, penalty, lagged friction |
| `Gripper.h/.cpp` | scripted waypoints, fixed dofs, gradient/Hessian masking |
| `Plasticity.h` | yield rule on rest curvature |
| `Simulator.h/.cpp` | `step()`: predict, Newton with line search, update |
| `Scenes.cpp` | cantilever, twist buckling, single peg, harness board |

Any `.cpp` in `src/` other than `main.cpp` is compiled into `cable_core`; any `.cpp` in
`tests/` becomes its own test. Re-running CMake is not needed after adding files.

**State layout:** each node has 4 unknowns `(x, y, z, θ)`; `θ_i` is the angle of edge `i`
(from node `i` to `i+1`). The last node's `θ` is unused and fixed.

## Milestones

| Due | Milestone | Validation |
|---|---|---|
| 02.11 | Rod state, stretch, gravity, implicit Euler + Newton, viewer | hanging chain; Φ decreases every Newton iteration |
| 09.11 | Bending, finite-difference checks | cantilever tip deflection δ = qL⁴/(8B) |
| 16.11 | Time-parallel frames, θ unknowns, twist | rigid motion → zero energy; planar bend → zero twist; twist buckling |
| 24.11 | **Minimal target:** peg contact, grippers, single-peg routing | penetration < 5 % of r, no tunneling |
| 30.11 | Lagged friction, plasticity | capstan ratio e^{μφ}; elastic vs plastic release |
| 07.12 | **Desired target:** harness board, 3–4 pegs + U-clip, three materials | side-by-side release |
| 15.12 | Tuning, rendering, **final presentation** | |

Bonus: self-contact, cable sliding through a ring clip, gripper hand-over, Blender rendering.

## References

1. Bergou, Wardetzky, Robinson, Audoly, Grinspun. *Discrete Elastic Rods.* SIGGRAPH 2008.
2. Bergou, Audoly, Vouga, Wardetzky, Grinspun. *Discrete Viscous Threads.* SIGGRAPH 2010.
3. Spillmann, Teschner. *CoRdE: Cosserat Rod Elements.* SCA 2007.
4. Bertails et al. *Super-Helices for Predicting the Dynamics of Natural Hair.* SIGGRAPH 2006.
5. Umetani, Schmidt, Stam. *Position-Based Elastic Rods.* SCA 2014.
