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
├─ tools/                 headless simulation exporter (`export_scene`)
├─ blender/               Blender Cycles/EEVEE offline rendering scripts
└─ docs/                  project plan
```

Planned modules in `src/` (added as we go):

| File | Role |
|---|---|
| `Rod.h/.cpp` | state q, v; rest lengths, rest curvature; reference frames |
| `Frames.h` | parallel transport, reference twist, material frames (templated for TinyAD) |
| `RodEnergy.h/.cpp` | TinyAD elements: stretch, bend + twist |
| `Contact.h/.cpp` | peg, U-clip and ring clip distance functions, penalty, lagged friction, collision-free step length |
| `SelfContact.h/.cpp` | contact of the cable with itself: edge pairs, penalty |
| `CollisionStep.h` | how far a Newton step may go before the cable hits a ring or another strand |
| `Gripper.h/.cpp` | scripted waypoints, fixed dofs, gradient/Hessian masking |
| `Plasticity.h` | yield rule on rest curvature |
| `Simulator.h/.cpp` | `step()`: predict, Newton with line search, update |
| `TautRoute.h/.cpp` | shortest path around posts; the harness grippers follow it |
| `ShapeMetrics.h` | how much of its routed shape a cable keeps |
| `FrankaIK.h` | 7-DOF Franka Emika Panda modified-DH FK + damped least-squares IK |
| `Scenes.cpp` | cantilever, twist buckling, single peg, harness board, overhand knot, ring clip, gripper hand-over, Franka arm routing |
| `HarnessView.h` | viewer part of the harness board: three materials side by side |

Any `.cpp` in `src/` other than `main.cpp` is compiled into `cable_core`; any `.cpp` in
`tests/` becomes its own test. Re-running CMake is not needed after adding files.

**State layout:** each node has 4 unknowns `(x, y, z, θ)`; `θ_i` is the angle of edge `i`
(from node `i` to `i+1`). The last node's `θ` is unused and fixed.

## Harness board

The viewer opens on this scene; press **Play**. The same job runs on three boards, one per
material. Phases (`kHarnessTimeline` in `Scenes.h`):

| Until | What happens |
|---|---|
| 5.0 s | the tip gripper threads the cable around four pegs on alternating sides; the tail gripper feeds the cable through the dark guide on the left, so only the part in front of it bends |
| 6.2 s | the tip is lifted over the clip wall and pressed down into the U-clip |
| 7.3 s | hold, then the tip gripper opens |
| 8.4 s | pegs and clip alone hold the cable |
| 8.8 s | pegs and clip sink into the board, like retractable pins (can be switched off) |
| 11.0 s | the cable relaxes; the thin black line is the routed shape |

The elastic cable straightens, the semi-plastic one keeps about half of its bend, the plastic
one nearly all. `test_harness_board` checks this, together with convergence, penetration
(< 5 % of the cable radius for pegs and clip) and that the cable stays in the clip.

## Offline rendering (Blender)

Export any showcase scene to a JSON frame cache (centerline positions, material directors `m1`,
fixtures, and animated gripper jaws) and render photorealistic stills or MP4 videos with Blender Cycles:

```bash
./blender/render_all.sh stills          # hero stills of all scenes -> output/renders/stills/
./blender/render_all.sh video harness   # 30 fps Cycles MP4 -> output/renders/videos/harness.mp4
```

You can also capture Polyscope PNG frames directly via the **record PNGs** checkbox in `./build/cable_sim`.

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

Bonus, done (all four targets):

| Bonus | Scenes in the viewer | Validation |
|---|---|---|
| Self-contact with friction | *Overhand knot*; *Twist buckling* (*6-turn loop* preset) | knot stays tied (knot determinant); bending energy → πB/R for a thin cable; twist + writhe = applied turns |
| Cable sliding through a closed ring clip with friction | *Ring clip* (*Hold* / *Slip* presets) | tension ratio e^{μπ} (soft cable) and (1 + sin β)/(1 − sin β), tan β = μ (stiff cable, touches at one point) |
| Two grippers handing the cable over | *Gripper hand-over* | `test_gripper_handover`: zero-jump hand-over during dual hold, < 5 % penetration, all 4 pegs + U-clip seated |
| Offline rendering in Blender | `export_scene` + `blender/render_cable.py` | Cycles GPU tube sweep with exact DER `m1` twist stripes, metallic fixtures, animated grippers |
| Franka Emika Panda pick-and-route | *Franka arm routing* (`export_scene franka`) | `test_franka_routing`: 7-DOF DLS IK (< 0.03 mm TCP error), cable pick-up, 4-peg slalom, U-clip press & release |

## References

1. Bergou, Wardetzky, Robinson, Audoly, Grinspun. *Discrete Elastic Rods.* SIGGRAPH 2008.
2. Bergou, Audoly, Vouga, Wardetzky, Grinspun. *Discrete Viscous Threads.* SIGGRAPH 2010.
3. Spillmann, Teschner. *CoRdE: Cosserat Rod Elements.* SCA 2007.
4. Bertails et al. *Super-Helices for Predicting the Dynamics of Natural Hair.* SIGGRAPH 2006.
5. Umetani, Schmidt, Stam. *Position-Based Elastic Rods.* SCA 2014.
