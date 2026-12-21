# Cable Routing with Discrete Elastic Rods

Plugging a cable into a machine is easy for a person and surprisingly hard for a robot: the cable
bends, springs back, twists and gets caught on things. This project simulates exactly that. Robot
grippers pull a flexible cable around pegs and press it into a clip, the way wire harnesses are
assembled in a factory.

![Three cables of different materials are routed around four pegs, pressed into a clip and released](docs/media/harness.gif)

Here the same job is done with three cables. Once the pegs disappear, you can see what each one is
made of: the blue cable is elastic and springs back straight, the orange one keeps about half of its
bend, and the green one stays almost exactly as it was routed.

Built by Rayane Charif Chefchaouni, Baudoin Coispeau and Darius Foodeei (Group N) for the course
Physically-Based Simulation in Computer Graphics at ETH Zürich. The original idea is in the
[project plan](docs/Project_Plan_Cable_Routing.pdf).

## Try it

You need a C++20 compiler and CMake 3.25 or newer. The first build also needs internet, because it
downloads the libraries for you.

```bash
cmake --preset release
cmake --build --preset release
./build/cable_sim
```

A window opens with the harness board. Unfold the **Simulation** panel on the right and press
**Play**. In the same panel you can switch to another scene, or change things like stiffness and
friction and press **Reset** to see what happens.

## What you can see

- **Harness board:** the scene from the animation above ([video](output/renders/videos/harness.mp4)).
- **Gripper hand-over:** two robot arms share the job, and one passes the cable to the other halfway
  through ([video](output/renders/videos/handover.mp4)).
- **Franka arm routing:** a single arm picks the cable up and does everything itself
  ([video](output/renders/videos/franka.mp4)).
- **Overhand knot:** pull on both ends and the knot tightens. Turn self-contact off and the cable
  passes through itself, so the knot falls apart ([video](output/renders/videos/knot.mp4)).
- **Ring clip:** a cable hangs through a ring. With enough friction it stays
  ([video](output/renders/videos/ring_hold.mp4)), with too little it slides out
  ([video](output/renders/videos/ring_slip.mp4)).
- **Twist buckling:** twist a cable far enough and it pops into a loop
  ([video](output/renders/videos/twist_loop.mp4)).

There are also three simpler scenes (single peg, cantilever and hanging cable), used to build things
up step by step and to compare with theory.

## How it works

The cable is cut into a chain of short segments, a model called *Discrete Elastic Rods*. Stretching,
bending or twisting the chain costs energy, and so does pushing it into a peg, a clip or itself. At
every time step the solver looks for the shape that balances these energies with the cable's inertia,
gravity and friction. It also limits how far the cable can move in one go, so it cannot jump through
a peg.
Soft materials get one extra rule: bend them too far and they remember part of the new shape.

To make sure the result is more than a nice picture, 20 tests compare it with known formulas and run
whole scenes from start to end:

```bash
ctest --preset release -j4
```

## More details

<details>
<summary>What the tests check</summary>

| Topic | What is checked |
|---|---|
| Stretch, bending | strain of a hanging chain; tip deflection of a cantilever, δ = qL⁴/(8B) |
| Twist | rigid motion gives zero energy, a planar bend zero twist; twist + writhe = applied turns |
| Solver | every step converges, and the objective never increases within a step |
| Contact | penetration stays below 5 % of the cable radius, nothing passes through a peg |
| Friction | tension ratio around a peg, e^{μφ}, and through a ring, e^{μπ} |
| Self-contact | the knot stays tied (knot determinant) |
| Harness board | the cable passes all four pegs, stays in the clip, and keeps the expected share of its bend |
| Robot arms | inverse kinematics within 0.5 mm of the target; no jump of the cable at pick-up or hand-over |

</details>

<details>
<summary>Rendering videos with Blender</summary>

This needs Blender, and ffmpeg for videos. The Panda arm meshes are downloaded on first use.

```bash
./blender/render_all.sh stills          # images of the main scenes -> output/renders/stills/
./blender/render_all.sh video harness   # 30 fps video -> output/renders/videos/harness.mp4
```

Scene names for `video`: `harness`, `handover`, `franka`, `knot`, `knot_no_self`, `twist_loop`,
`ring_hold`, `ring_slip`. The script exports each scene once to `output/cache/`; delete the file there
to export it again after changing the simulation.

Without Blender, tick **record PNGs** in the viewer to save its frames to `output/capture/`.

</details>

<details>
<summary>Directory layout</summary>

```
cable-routing-der/
├─ CMakeLists.txt         cable_core library, cable_sim viewer, export_scene, one executable per test
├─ CMakePresets.json      release, relwithdebinfo, debug
├─ cmake/                 dependency fetching (Eigen, GLFW, Polyscope, TinyAD)
├─ src/                   simulator (cable_core) and viewer (main.cpp)
├─ tests/                 each .cpp becomes a test executable (return 0 = pass)
├─ tools/                 export_scene: runs a scene without a window and writes it to JSON
├─ blender/               offline rendering of the exported scenes
├─ output/renders/videos/ rendered demo videos (everything else in output/ is ignored)
└─ docs/                  project plan, README images
```

Any `.cpp` in `src/` other than `main.cpp` is compiled into `cable_core`; any `.cpp` in `tests/`
becomes its own test. Re-running CMake is not needed after adding files.

</details>

<details>
<summary>Source files</summary>

| File in `src/` | Role |
|---|---|
| `Types.h` | Eigen aliases, state layout |
| `Rod.h/.cpp` | state q, v; rest lengths, rest curvature; reference frames |
| `Frames.h` | parallel transport, reference twist, material frames (templated for TinyAD) |
| `RodEnergy.h/.cpp` | TinyAD elements: stretch, bend, twist |
| `Contact.h/.cpp` | peg, U-clip and ring clip distance functions, penalty, lagged friction, collision-free step length |
| `SelfContact.h/.cpp` | contact of the cable with itself: edge pairs, penalty |
| `CollisionStep.h` | how far a Newton step may go before the cable hits a ring or another strand |
| `Plasticity.h` | yield rule on rest curvature |
| `BoundaryConditions.h/.cpp` | fixed dofs, gradient/Hessian masking |
| `Gripper.h/.cpp` | scripted waypoints that drive fixed dofs |
| `Simulator.h/.cpp` | `step()`: predict, Newton with line search, update |
| `TautRoute.h/.cpp` | shortest path around posts; the harness grippers follow it |
| `FrankaIK.h` | 7-DOF Franka Emika Panda kinematics (modified DH) and damped least-squares IK |
| `Scenes.h/.cpp` | all scenes listed above |
| `ShapeMetrics.h` | how much of its routed shape a cable keeps |
| `main.cpp` | viewer |
| `HarnessView.h` | viewer part of the harness board: three materials side by side |
| `GripperJaws.h`, `BoxMesh.h` | where to draw gripper fingers; box meshes |

**State layout:** each node has 4 unknowns `(x, y, z, θ)`; `θ_i` is the angle of edge `i` (from node `i` to `i+1`).
The last node's `θ` is unused and fixed.

</details>

<details>
<summary>Harness board timeline</summary>

Set by `kHarnessTimeline` in `Scenes.h`:

| Until | What happens |
|---|---|
| 5.0 s | the tip gripper threads the cable around four pegs on alternating sides; the tail gripper feeds the cable through the dark guide on the left, so only the part in front of it bends |
| 6.2 s | the tip is lifted over the clip wall and pressed down into the U-clip |
| 7.3 s | hold, then the tip gripper opens |
| 8.4 s | pegs and clip alone hold the cable |
| 8.8 s | pegs and clip sink into the board, like retractable pins (can be switched off) |
| 11.0 s | the cable relaxes; the thin black line is the routed shape |

</details>

<details>
<summary>Build presets</summary>

| Preset | Folder | Use |
|---|---|---|
| `release` | `build/` | normal use |
| `relwithdebinfo` | `build-relwithdebinfo/` | profiling |
| `debug` | `build-debug/` | assertions on; simulations run slowly |

</details>

<details>
<summary>Course milestones</summary>

| Due | Milestone |
|---|---|
| 02.11 | Rod state, stretch, gravity, implicit Euler + Newton, viewer |
| 09.11 | Bending, finite-difference checks |
| 16.11 | Time-parallel frames, θ unknowns, twist |
| 24.11 | **Minimal target:** peg contact, grippers, single-peg routing |
| 30.11 | Lagged friction, plasticity |
| 07.12 | **Desired target:** harness board, 3–4 pegs + U-clip, three materials |
| 15.12 | Tuning, rendering, final presentation |

Bonus: self-contact with friction, ring clip with friction, two-gripper hand-over, Franka Panda
pick-and-route, offline rendering in Blender.

</details>

<details>
<summary>References</summary>

1. Bergou, Wardetzky, Robinson, Audoly, Grinspun. *Discrete Elastic Rods.* SIGGRAPH 2008.
2. Bergou, Audoly, Vouga, Wardetzky, Grinspun. *Discrete Viscous Threads.* SIGGRAPH 2010.
3. Spillmann, Teschner. *CoRdE: Cosserat Rod Elements.* SCA 2007.
4. Bertails et al. *Super-Helices for Predicting the Dynamics of Natural Hair.* SIGGRAPH 2006.
5. Umetani, Schmidt, Stam. *Position-Based Elastic Rods.* SCA 2014.

</details>
