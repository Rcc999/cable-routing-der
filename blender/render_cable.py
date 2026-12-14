"""Offline photorealistic renderer for Cable Routing (DER) simulations in Blender 4+/5+.

Usage:
    blender --background --python blender/render_cable.py -- \
        --input output/harness.json \
        --output output/renders/harness \
        --engine CYCLES --samples 48 --resolution 1280x720 \
        --frames 0:660:2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import bpy
from mathutils import Matrix, Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Render exported DER cable simulation in Blender.")
    p.add_argument("--input", required=True, help="Path to exported JSON cache from export_scene")
    p.add_argument("--output", required=True, help="Output directory (anim) or PNG path (still)")
    p.add_argument("--engine", default="CYCLES", choices=["CYCLES", "BLENDER_EEVEE"], help="Render engine")
    p.add_argument("--samples", type=int, default=48, help="Render samples")
    p.add_argument("--resolution", default="1280x720", help="WxH resolution")
    p.add_argument("--frames", default="", help="Frame range start:end:step (inclusive), or single integer")
    p.add_argument("--still", type=int, default=-1, help="Render only this single frame index to <output>.png")
    p.add_argument("--save-blend", default="", help="Optional path to save .blend file")
    p.add_argument("--stripe", action="store_true", help="Force twist stripe on all cables")
    p.add_argument("--tube-sides", type=int, default=24, help="Circumferential segments per cable")
    return p.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_render(engine: str, samples: int, width: int, height: int, fps: int) -> None:
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    scene.view_settings.view_transform = "AgX" if "AgX" in [
        i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items
    ] else "Filmic"
    if scene.view_settings.view_transform == "AgX":
        for look in ("AgX - Medium High Contrast", "AgX - Punchy"):
            try:
                scene.view_settings.look = look
                break
            except Exception:
                pass
    scene.view_settings.exposure = -0.35

    if engine == "CYCLES":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 2

        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.refresh_devices()
            gpu_enabled = False
            for backend in ("METAL", "CUDA", "OPTIX", "HIP"):
                try:
                    prefs.compute_device_type = backend
                    prefs.refresh_devices()
                    for dev in prefs.devices:
                        if dev.type == backend:
                            dev.use = True
                            gpu_enabled = True
                        else:
                            dev.use = False
                    if gpu_enabled:
                        break
                except Exception:
                    continue
            scene.cycles.device = "GPU" if gpu_enabled else "CPU"
        except Exception:
            scene.cycles.device = "CPU"
    else:
        scene.render.engine = "BLENDER_EEVEE"
        if hasattr(scene, "eevee"):
            if hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = samples


def make_principled_material(
    name: str,
    color: tuple[float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.4,
    coat: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    return mat


def make_cable_material(
    name: str,
    color: tuple[float, float, float],
    stripe_color: tuple[float, float, float],
    show_stripe: bool,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.28
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.35
        bsdf.inputs["Coat Roughness"].default_value = 0.16

    if not show_stripe:
        bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
        return mat

    # Use U coordinate (angle around the DER material frame m1) to paint a crisp longitudinal stripe.
    uv_node = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv_node.outputs["UV"], sep.inputs["Vector"])

    # Stripe where U < 0.14 (aligned with +m1)
    cmp = nt.nodes.new("ShaderNodeMath")
    cmp.operation = "LESS_THAN"
    cmp.inputs[1].default_value = 0.14
    nt.links.new(sep.outputs["X"], cmp.inputs[0])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value = (color[0], color[1], color[2], 1.0)
    mix.inputs[7].default_value = (stripe_color[0], stripe_color[1], stripe_color[2], 1.0)
    nt.links.new(cmp.outputs["Value"], mix.inputs["Factor"])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    return mat


def setup_studio_lighting(target: Vector, scale: float, has_board: bool) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.24, 0.26, 0.30, 1.0)
    bg.inputs["Strength"].default_value = 0.35

    # Matte neutral studio tabletop beneath everything for crisp contact shadows
    floor_z = -0.036 if has_board else target.z - 0.35 * scale
    bpy.ops.mesh.primitive_plane_add(size=max(6.0, 12.0 * scale), location=(target.x, target.y, floor_z))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    floor.data.materials.append(make_principled_material("StudioFloorMat", (0.22, 0.24, 0.27), 0.0, 0.85))

    def add_area_light(name: str, offset: Vector, energy: float, size: float, color: tuple[float, float, float]) -> None:
        light_data = bpy.data.lights.new(name=name, type="AREA")
        light_data.energy = energy
        light_data.size = size
        light_data.color = color
        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        scene.collection.objects.link(light_obj)
        light_obj.location = target + offset
        direction = (target - light_obj.location).normalized()
        light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    d = max(0.6, 1.8 * scale)
    # Key light (warm, front-right-top) — balanced for AgX so saturated cables & brushed metal pop
    add_area_light("KeyLight", Vector((0.70 * d, -0.80 * d, 1.05 * d)), 24.0 * d * d, 0.55 * d, (1.0, 0.96, 0.91))
    # Fill light (soft cool, front-left)
    add_area_light("FillLight", Vector((-0.95 * d, -0.55 * d, 0.70 * d)), 8.0 * d * d, 0.95 * d, (0.84, 0.92, 1.0))
    # Rim light (crisp back highlight on metallic pegs & cable tops)
    add_area_light("RimLight", Vector((0.15 * d, 0.95 * d, 0.75 * d)), 16.0 * d * d, 0.60 * d, (0.94, 0.97, 1.0))


def setup_camera(eye: list[float], target: list[float], lens: float) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = lens
    cam_data.clip_start = 0.002
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(eye)
    direction = (Vector(target) - cam_obj.location).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj
    return cam_obj


def rows_to_matrix(axes: list[list[float]]) -> Matrix:
    """Convert row-basis 3x3 (rows = local X, Y, Z in world) to Blender 4x4 rotation matrix."""
    # Column j of R is local basis vector j = axes[j]
    return Matrix((
        (axes[0][0], axes[1][0], axes[2][0], 0.0),
        (axes[0][1], axes[1][1], axes[2][1], 0.0),
        (axes[0][2], axes[1][2], axes[2][2], 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))


def rot3_to_matrix(rot: list[list[float]]) -> Matrix:
    """Convert standard 3x3 rotation matrix (columns = local X, Y, Z in world) to Blender 4x4."""
    return Matrix((
        (rot[0][0], rot[0][1], rot[0][2], 0.0),
        (rot[1][0], rot[1][1], rot[1][2], 0.0),
        (rot[2][0], rot[2][1], rot[2][2], 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))


class FrankaArmRig:
    """Official 7-DOF Franka Emika Panda CAD rig loaded from MuJoCo Menagerie OBJ assets + panda.xml."""

    def __init__(self, cable_radius: float, prefix: str = "Panda") -> None:
        self.cable_radius = cable_radius
        assets_dir = Path(__file__).resolve().parent / "assets" / "franka_panda"
        xml_path = assets_dir / "panda.xml"
        if not xml_path.exists():
            raise FileNotFoundError(
                f"Official Franka Panda assets not found at {assets_dir}. "
                "Run ./blender/fetch_franka_assets.sh first."
            )

        # Photorealistic AgX studio materials matching the real Franka Emika Panda finish
        mats: dict[str, bpy.types.Material] = {
            "white": make_principled_material(f"{prefix}_White", (0.86, 0.87, 0.89), metallic=0.04, roughness=0.22, coat=0.45),
            "off_white": make_principled_material(f"{prefix}_OffWhite", (0.72, 0.75, 0.77), metallic=0.10, roughness=0.28, coat=0.25),
            "black": make_principled_material(f"{prefix}_Black", (0.045, 0.048, 0.055), metallic=0.22, roughness=0.36),
            "light_blue": make_principled_material(f"{prefix}_Blue", (0.02, 0.34, 0.72), metallic=0.05, roughness=0.25, coat=0.40),
            "green": make_principled_material(f"{prefix}_GreenLED", (0.05, 0.85, 0.15), metallic=0.0, roughness=0.20),
        }
        # Subtle emissive glow on the Panda status LEDs
        for led_name, col, strength in (
            ("green", (0.08, 0.95, 0.22, 1.0), 4.0),
            ("light_blue", (0.04, 0.48, 0.98, 1.0), 1.8),
        ):
            bsdf = mats[led_name].node_tree.nodes.get("Principled BSDF")
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = col
                bsdf.inputs["Emission Strength"].default_value = strength

        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Map mesh name -> .obj filename
        mesh_files: dict[str, Path] = {}
        for m in root.findall(".//asset/mesh"):
            fn = m.attrib.get("file", "")
            if not fn.endswith(".obj"):
                continue
            name = m.attrib.get("name", Path(fn).stem)
            mesh_files[name] = assets_dir / fn

        self.bodies: dict[str, bpy.types.Object] = {}
        target_bodies = [
            "link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7",
            "hand", "left_finger", "right_finger",
        ]

        # Import each official visual OBJ mesh directly into its body Empty (preserving native Z-up CAD normals)
        for body_elem in root.findall(".//worldbody//body"):
            bname = body_elem.attrib.get("name", "")
            if bname not in target_bodies:
                continue

            parent = bpy.data.objects.new(f"{prefix}_{bname}", None)
            bpy.context.scene.collection.objects.link(parent)
            self.bodies[bname] = parent

            for geom in body_elem.findall("geom"):
                if geom.attrib.get("class") != "visual":
                    continue
                mname = geom.attrib.get("mesh", "")
                mat_name = geom.attrib.get("material", "white")
                obj_path = mesh_files.get(mname)
                if obj_path is None or not obj_path.exists():
                    continue

                bpy.ops.wm.obj_import(
                    filepath=str(obj_path),
                    forward_axis="Y",
                    up_axis="Z",
                )
                for imported in list(bpy.context.selected_objects):
                    imported.name = f"{prefix}_{bname}_{mname}"
                    imported.parent = parent
                    imported.data.materials.clear()
                    imported.data.materials.append(mats.get(mat_name, mats["white"]))
                    for poly in imported.data.polygons:
                        poly.use_smooth = True

    def update(self, franka_frame: dict[str, Any]) -> None:
        tfs = franka_frame["transforms"]
        finger_open = float(franka_frame["finger_open"])

        def world_mat(idx: int) -> Matrix:
            return Matrix.Translation(Vector(tfs[idx]["pos"])) @ rot3_to_matrix(tfs[idx]["rot"])

        # link0 .. link7 match T[0] .. T[7] identically to the modified-DH convention in panda.xml
        for k in range(8):
            self.bodies[f"link{k}"].matrix_world = world_mat(k)

        # hand sits at flange T[8] rotated -pi/4 about Z (identical to T[9] shifted -0.1034 along Z)
        M_hand = world_mat(8) @ Matrix.Rotation(-0.25 * math.pi, 4, "Z")
        self.bodies["hand"].matrix_world = M_hand

        # Official Panda fingers mount at z = +0.0584 in hand frame and slide along +/-Y (max 0.04 m)
        slide = min(0.04, self.cable_radius + finger_open)
        self.bodies["left_finger"].matrix_world = M_hand @ Matrix.Translation(Vector((0.0, slide, 0.0584)))
        self.bodies["right_finger"].matrix_world = (
            M_hand @ Matrix.Translation(Vector((0.0, -slide, 0.0584))) @ Matrix.Rotation(math.pi, 4, "Z")
        )


def add_beveled_box(
    name: str,
    center: list[float],
    half: list[float],
    axes: list[list[float]] | None,
    mat: bpy.types.Material,
    bevel_width: float = 0.0005,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    obj = bpy.context.active_object
    obj.name = name
    for v in obj.data.vertices:
        v.co.x *= half[0]
        v.co.y *= half[1]
        v.co.z *= half[2]
    obj.data.update()
    if bevel_width > 0.0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = min(bevel_width, 0.35 * min(half))
        bev.segments = 2
    if axes is not None:
        obj.matrix_world = Matrix.Translation(Vector(center)) @ rows_to_matrix(axes)
    else:
        obj.location = Vector(center)
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def add_peg(name: str, peg: dict[str, Any], mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=48,
        radius=peg["radius"],
        depth=2.0 * peg["half_height"],
        location=Vector(peg["center"]),
    )
    obj = bpy.context.active_object
    obj.name = name
    axis = Vector(peg["axis"]).normalized()
    obj.rotation_euler = Vector((0.0, 0.0, 1.0)).rotation_difference(axis).to_euler()
    bev = obj.modifiers.new("Bevel", "BEVEL")
    bev.width = min(0.0012, 0.15 * peg["radius"])
    bev.segments = 3
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def add_ring(name: str, ring: dict[str, Any], mat: bpy.types.Material) -> bpy.types.Object:
    axis = Vector(ring["axis"]).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(axis.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = (ref - ref.dot(axis) * axis).normalized()
    v = axis.cross(u).normalized()
    center = Vector(ring["center"])
    R = ring["ring_radius"]
    w = ring["wire_radius"]

    slices, sides = 64, 24
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    for i in range(slices):
        a = 2.0 * math.pi * i / slices
        radial = math.cos(a) * u + math.sin(a) * v
        for j in range(sides):
            b = 2.0 * math.pi * j / sides
            p = center + (R + w * math.cos(b)) * radial + (w * math.sin(b)) * axis
            verts.append((p.x, p.y, p.z))
            i1 = (i + 1) % slices
            j1 = (j + 1) % sides
            faces.append((i * sides + j, i1 * sides + j, i1 * sides + j1, i * sides + j1))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def compute_tube_vertices(
    positions: list[list[float]],
    directors: list[list[float]],
    radius: float,
    sides: int,
) -> list[tuple[float, float, float]]:
    """Compute swept circular cross-section vertices using the exact DER material directors m1."""
    n = len(positions)
    pts = [Vector(p) for p in positions]
    dirs = [Vector(d) for d in directors]

    # Smooth node tangents & material directors m1
    verts: list[tuple[float, float, float]] = []
    cos_lut = [math.cos(2.0 * math.pi * j / sides) for j in range(sides)]
    sin_lut = [math.sin(2.0 * math.pi * j / sides) for j in range(sides)]

    for i in range(n):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
            m1_raw = dirs[0]
        elif i == n - 1:
            t = (pts[n - 1] - pts[n - 2]).normalized()
            m1_raw = dirs[n - 2]
        else:
            t0 = (pts[i] - pts[i - 1]).normalized()
            t1 = (pts[i + 1] - pts[i]).normalized()
            t = t0 + t1
            t = t.normalized() if t.length > 1e-12 else t0
            m1_raw = dirs[i - 1] + dirs[i]

        m1 = m1_raw - m1_raw.dot(t) * t
        if m1.length < 1e-9:
            fallback = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.9 else Vector((1.0, 0.0, 0.0))
            m1 = (fallback - fallback.dot(t) * t).normalized()
        else:
            m1.normalize()
        m2 = t.cross(m1).normalized()

        p = pts[i]
        for j in range(sides):
            v = p + radius * (cos_lut[j] * m1 + sin_lut[j] * m2)
            verts.append((v.x, v.y, v.z))

    # End-cap centers (n*sides and n*sides + 1)
    verts.append((pts[0].x, pts[0].y, pts[0].z))
    verts.append((pts[-1].x, pts[-1].y, pts[-1].z))
    return verts


def create_cable_mesh_object(
    name: str,
    num_nodes: int,
    sides: int,
    init_positions: list[list[float]],
    init_directors: list[list[float]],
    radius: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    verts = compute_tube_vertices(init_positions, init_directors, radius, sides)
    faces: list[tuple[int, ...]] = []
    for i in range(num_nodes - 1):
        row0 = i * sides
        row1 = (i + 1) * sides
        for j in range(sides):
            j1 = (j + 1) % sides
            faces.append((row0 + j, row1 + j, row1 + j1, row0 + j1))

    # Start & end caps
    c0 = num_nodes * sides
    c1 = c0 + 1
    last_row = (num_nodes - 1) * sides
    for j in range(sides):
        j1 = (j + 1) % sides
        faces.append((c0, j1, j))
        faces.append((c1, last_row + j, last_row + j1))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)

    # UV map: u = circumference angle [0, 1), v = node index / (N - 1)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            v_idx = mesh.loops[loop_idx].vertex_index
            if v_idx >= num_nodes * sides:
                u_val = 0.5
                v_val = 0.0 if v_idx == c0 else 1.0
            else:
                node_i = v_idx // sides
                side_j = v_idx % sides
                u_val = side_j / sides
                v_val = node_i / max(1, num_nodes - 1)
            uv_layer.data[loop_idx].uv = (u_val, v_val)

    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def update_cable_mesh(
    obj: bpy.types.Object,
    positions: list[list[float]],
    directors: list[list[float]],
    radius: float,
    sides: int,
) -> None:
    verts = compute_tube_vertices(positions, directors, radius, sides)
    flat = [c for v in verts for c in v]
    obj.data.vertices.foreach_set("co", flat)
    obj.data.update()


def create_routed_ghost_curve(
    name: str,
    positions: list[list[float]],
    radius: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    curve_data = bpy.data.curves.new(name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.28 * radius
    curve_data.bevel_resolution = 4
    spline = curve_data.splines.new("POLY")
    spline.points.add(len(positions) - 1)
    for i, p in enumerate(positions):
        spline.points[i].co = (p[0], p[1], p[2], 1.0)
    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def parse_frame_list(args: argparse.Namespace, num_frames: int) -> list[int]:
    if args.still >= 0:
        return [min(args.still, num_frames - 1)]
    if not args.frames:
        return list(range(num_frames))
    if ":" not in args.frames:
        return [min(int(args.frames), num_frames - 1)]
    parts = [int(x) for x in args.frames.split(":")]
    start = parts[0]
    end = min(parts[1], num_frames - 1) if len(parts) > 1 else num_frames - 1
    step = parts[2] if len(parts) > 2 else 1
    return list(range(start, end + 1, step))


def main() -> None:
    args = parse_args()
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    width, height = (int(x) for x in args.resolution.lower().split("x"))
    fps = int(data.get("fps", 60))
    frames = data["frames"]
    num_frames = len(frames)

    clear_scene()
    configure_render(args.engine, args.samples, width, height, fps)

    cam = data["camera"]
    eye = cam["eye"]
    target = cam["target"]
    lens = float(cam.get("lens", 45.0))
    scale = (Vector(eye) - Vector(target)).length

    setup_studio_lighting(Vector(target), scale, has_board=bool(data.get("boards")))
    setup_camera(eye, target, lens)

    # Shared studio materials (linear sRGB-tuned for AgX contrast)
    peg_mat = make_principled_material("PegMetal", (0.42, 0.46, 0.52), metallic=0.90, roughness=0.24)
    clip_mat = make_principled_material("ClipMetal", (0.50, 0.54, 0.60), metallic=0.86, roughness=0.26)
    guide_mat = make_principled_material("GuideMetal", (0.10, 0.11, 0.13), metallic=0.72, roughness=0.34)
    ring_mat = make_principled_material("RingMetal", (0.60, 0.64, 0.70), metallic=0.94, roughness=0.16)
    ghost_mat = make_principled_material("RoutedGhost", (0.06, 0.06, 0.08), metallic=0.0, roughness=0.65)

    # Boards
    for b in data.get("boards", []):
        # Slightly darker linear albedo so matte fixture boards show crisp shadows & vivid cables
        bc = tuple(c * 0.62 for c in b["color"])
        bmat = make_principled_material(b["name"] + "_mat", bc, metallic=0.0, roughness=0.68)
        add_beveled_box(b["name"], b["center"], b["half"], None, bmat, bevel_width=0.002)

    # Retractable fixtures list: (obj, base_z, retract_height)
    retractables: list[tuple[bpy.types.Object, float, float]] = []

    for peg in data.get("pegs", []):
        obj = add_peg(peg["name"], peg, peg_mat)
        if peg.get("retracts", False):
            retractables.append((obj, obj.location.z, float(peg["retract_height"])))

    for uclip in data.get("uclips", []):
        mat = guide_mat if uclip.get("is_guide", False) else clip_mat
        for k, plate in enumerate(uclip["plates"]):
            obj = add_beveled_box(
                f"{uclip['name']}_p{k}",
                plate["center"],
                plate["half"],
                plate["axes"],
                mat,
                bevel_width=0.0004,
            )
            if uclip.get("retracts", False):
                retractables.append((obj, obj.location.z, float(uclip["retract_height"])))

    for ring in data.get("rings", []):
        add_ring(ring["name"], ring, ring_mat)

    # Cables
    cable_objs: list[tuple[bpy.types.Object, float]] = []
    ghost_objs: list[tuple[bpy.types.Object, int]] = []
    for idx, cdef in enumerate(data["cables"]):
        show_stripe = args.stripe or bool(cdef.get("show_stripe", False))
        cmat = make_cable_material(
            f"CableMat_{idx}_{cdef['name']}",
            tuple(cdef["color"]),
            tuple(cdef.get("stripe_color", [0.96, 0.96, 0.98])),
            show_stripe,
        )
        c0 = frames[0]["cables"][idx]
        obj = create_cable_mesh_object(
            f"Cable_{cdef['name']}",
            int(cdef["num_nodes"]),
            args.tube_sides,
            c0["positions"],
            c0["directors"],
            float(cdef["radius"]),
            cmat,
        )
        cable_objs.append((obj, float(cdef["radius"])))

        routed_frame = int(cdef.get("routed_frame", -1))
        if 0 <= routed_frame < num_frames:
            g_obj = create_routed_ghost_curve(
                f"RoutedGhost_{cdef['name']}",
                frames[routed_frame]["cables"][idx]["positions"],
                float(cdef["radius"]),
                ghost_mat,
            )
            g_obj.hide_render = True
            g_obj.hide_viewport = True
            ghost_objs.append((g_obj, routed_frame))

    # Grippers (two finger boxes each)
    gripper_objs: list[list[bpy.types.Object]] = []
    for idx, gdef in enumerate(data.get("grippers", [])):
        gmat = make_principled_material(
            f"GripperMat_{idx}_{gdef['name']}",
            tuple(gdef.get("color", [0.14, 0.15, 0.18])),
            metallic=0.78,
            roughness=0.30,
        )
        half = gdef["half"]
        fingers = [
            add_beveled_box(f"{gdef['name']}_f{side}", [0.0, 0.0, 0.0], half, None, gmat, bevel_width=0.0004)
            for side in range(2)
        ]
        gripper_objs.append(fingers)

    # Optional articulated 7-DOF Franka Emika Panda arm(s)
    num_frankas = int(data.get("num_frankas", 1 if data.get("has_franka", False) else 0))
    franka_rigs: list[FrankaArmRig] = [
        FrankaArmRig(float(data.get("franka_cable_radius", 0.0025)), prefix=f"Panda{idx}")
        for idx in range(num_frankas)
    ]

    def apply_frame(frame_idx: int) -> None:
        fr = frames[frame_idx]
        sink = float(fr.get("retract_sink", 0.0))

        for obj, base_z, retract_h in retractables:
            obj.location.z = base_z - sink * (retract_h - 2e-4)

        for idx, (obj, radius) in enumerate(cable_objs):
            cf = fr["cables"][idx]
            update_cable_mesh(obj, cf["positions"], cf["directors"], radius, args.tube_sides)

        for g_obj, routed_frame in ghost_objs:
            hidden = frame_idx < routed_frame
            g_obj.hide_render = hidden
            g_obj.hide_viewport = hidden

        for idx, fingers in enumerate(gripper_objs):
            gf = fr["grippers"][idx]
            visible = bool(gf.get("visible", True))
            for side in range(2):
                f_obj = fingers[side]
                f_obj.hide_render = not visible
                f_obj.hide_viewport = not visible
                if visible:
                    pose = gf["fingers"][side]
                    f_obj.matrix_world = Matrix.Translation(Vector(pose["center"])) @ rows_to_matrix(pose["axes"])

        if franka_rigs:
            arm_frames = fr.get("frankas") or ([fr["franka"]] if "franka" in fr else [])
            for rig, arm_fr in zip(franka_rigs, arm_frames):
                rig.update(arm_fr)

    frame_indices = parse_frame_list(args, num_frames)
    apply_frame(frame_indices[0])

    if args.save_blend:
        blend_path = Path(args.save_blend)
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()))

    if args.still >= 0:
        out_path = Path(args.output)
        if out_path.suffix.lower() != ".png":
            out_path = out_path.with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        apply_frame(frame_indices[0])
        bpy.context.scene.render.filepath = str(out_path.resolve())
        bpy.ops.render.render(write_still=True)
        print(f"[render_cable] Wrote still frame {frame_indices[0]} -> {out_path}")
    else:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        for out_k, frame_idx in enumerate(frame_indices):
            apply_frame(frame_idx)
            frame_file = out_dir / f"frame_{out_k:05d}.png"
            bpy.context.scene.render.filepath = str(frame_file.resolve())
            bpy.ops.render.render(write_still=True)
            print(f"[render_cable] Rendered {out_k + 1}/{len(frame_indices)} (sim frame {frame_idx}) -> {frame_file}")


if __name__ == "__main__":
    main()
