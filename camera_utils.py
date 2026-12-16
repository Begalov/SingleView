"""bpy-side camera parameter utilities for the SingleView pipeline.

Two JSON shapes are understood (see README.md):

Shape A - full pose, produced by the Blender dataset pipeline::

    {"camera": {"location": [...], "rotation_euler": [...],
                "rotation_quaternion": [...], "focal_length_mm": ...,
                "sensor_width_mm": ..., "shift_x": ..., "shift_y": ...},
     "render": {"width": ..., "height": ...}}

Shape B - MoGe-2 inference output, intrinsics only (no pose)::

    {"resolution": [w, h], "intrinsics": [[...3x3...]],
     "intrinsics_px": {"fx": ..., "fy": ..., "cx": ..., "cy": ...},
     "fov_x_deg": ..., "fov_y_deg": ..., "depth_m": {...}}

Blender intrinsics convention (sensor_fit='HORIZONTAL', sensor_width S mm,
lens L mm, render WxH) - verified empirically on Blender 5.3 with
view_frame / world_to_camera_view probes and Cycles renders of a sphere on
the optical axis::

    fx_px = fy_px = L * W / S            (square pixels)
    cx_px = W * (0.5 - shift_x)
    cy_px = H * 0.5 + shift_y * W        (rows measured from the TOP)

Inverting shape B pixel intrinsics into Blender camera data::

    L        = fx_px * S / W
    shift_x  = 0.5 - cx_px / W
    shift_y  = (cy_px - H * 0.5) / W

Note the sign of shift_x: a positive shift moves the principal point LEFT in
Blender (opposite of the naive ``cx = W * (0.5 + shift_x)`` guess).
"""
import json
import math
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector
from bpy_extras.object_utils import world_to_camera_view

DEFAULT_SENSOR_WIDTH_MM = 36.0
DEFAULT_SENSOR_FIT = "HORIZONTAL"


def load_camera_params(path):
    """Parse a camera-parameters JSON file and detect its shape.

    Args:
        path: filesystem path to the JSON file.

    Returns:
        dict with a "shape" key ("A" for full-pose pipeline params, "B" for
        MoGe-2 intrinsics-only params) plus normalized fields:
        shape A -> location, rotation_euler, rotation_quaternion,
        focal_length_mm, sensor_width_mm, shift_x, shift_y, render;
        shape B -> resolution [w, h], intrinsics_px {fx, fy, cx, cy},
        sensor_width_mm.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: the JSON is not a recognized camera-params shape, or a
            required field is missing/malformed.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    if "camera" in data:
        return _parse_shape_a(data, path)
    if "intrinsics_px" in data or "fov_x_deg" in data or "intrinsics" in data:
        return _parse_shape_b(data, path)
    raise ValueError(
        f"{path}: unrecognized camera params shape; expected a top-level "
        "'camera' key (shape A) or 'intrinsics_px'/'fov_x_deg' (shape B)")


def _parse_shape_a(data, path):
    """Normalize a full-pose (shape A) JSON payload."""
    cam = data["camera"]
    if not isinstance(cam, dict):
        raise ValueError(f"{path}: 'camera' must be an object")
    location = _vec(cam.get("location"), 3, "camera.location", path)
    euler = _vec(cam.get("rotation_euler"), 3, "camera.rotation_euler", path) \
        if cam.get("rotation_euler") is not None else None
    quat = _vec(cam.get("rotation_quaternion"), 4, "camera.rotation_quaternion", path) \
        if cam.get("rotation_quaternion") is not None else None
    if euler is None and quat is None:
        raise ValueError(f"{path}: shape A requires 'camera.rotation_euler' "
                         "or 'camera.rotation_quaternion'")
    if cam.get("focal_length_mm") is None:
        raise ValueError(f"{path}: shape A requires 'camera.focal_length_mm'")
    render = data.get("render")
    if render is not None:
        if not isinstance(render, dict) or "width" not in render or "height" not in render:
            raise ValueError(f"{path}: 'render' must be an object with width and height")
        render = {"width": int(render["width"]), "height": int(render["height"])}
    return {
        "shape": "A",
        "location": location,
        "rotation_euler": euler,
        "rotation_quaternion": quat,
        "focal_length_mm": float(cam["focal_length_mm"]),
        "sensor_width_mm": float(cam.get("sensor_width_mm", DEFAULT_SENSOR_WIDTH_MM)),
        "shift_x": float(cam.get("shift_x", 0.0)),
        "shift_y": float(cam.get("shift_y", 0.0)),
        "render": render,
    }


def _parse_shape_b(data, path):
    """Normalize an intrinsics-only (shape B, MoGe-2) JSON payload."""
    res = data.get("resolution")
    if not isinstance(res, (list, tuple)) or len(res) != 2:
        raise ValueError(f"{path}: shape B requires 'resolution' as [width, height]")
    width, height = int(res[0]), int(res[1])
    px = data.get("intrinsics_px")
    if px is not None:
        intrinsics_px = {k: float(px[k]) for k in ("fx", "fy", "cx", "cy")}
    else:
        kin = data.get("intrinsics")
        if not isinstance(kin, (list, tuple)) or len(kin) != 3:
            raise ValueError(f"{path}: shape B requires 'intrinsics_px' or a 3x3 "
                             "'intrinsics' matrix")
        intrinsics_px = {
            "fx": float(kin[0][0]) * width,
            "fy": float(kin[1][1]) * height,
            "cx": float(kin[0][2]) * width,
            "cy": float(kin[1][2]) * height,
        }
    return {
        "shape": "B",
        "resolution": [width, height],
        "intrinsics_px": intrinsics_px,
        "sensor_width_mm": float(data.get("sensor_width_mm", DEFAULT_SENSOR_WIDTH_MM)),
    }


def _vec(value, length, field, path):
    """Coerce a JSON list to a float vector of the expected length."""
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{path}: {field} must be a list of {length} numbers")
    return [float(v) for v in value]


def find_camera(scene, name=None):
    """Return the camera object to correct, or None.

    Args:
        scene: the bpy scene to search.
        name: optional object name; when given, only that camera matches.

    Resolution order: named object (if a camera), then scene.camera, then the
    first CAMERA object in the scene.
    """
    if name is not None:
        obj = scene.objects.get(name)
        return obj if obj is not None and obj.type == "CAMERA" else None
    if scene.camera is not None and scene.camera.type == "CAMERA":
        return scene.camera
    for obj in scene.objects:
        if obj.type == "CAMERA":
            return obj
    return None


def apply_camera_params(camera_obj, params, scene=None):
    """Mutate an existing camera object/data from parsed params.

    Shape A sets location, rotation (rotation_euler preferred, falling back
    to rotation_quaternion in wxyz order), lens, sensor_width, sensor_fit,
    shift_x/shift_y, and - when a scene is given - the render resolution.
    Shape B corrects only the intrinsics (lens + sensor shift, sensor_width
    default 36 mm, sensor_fit HORIZONTAL) and leaves pose and render
    resolution untouched.

    Raises:
        ValueError: params carry an unrecognized shape.
    """
    shape = params.get("shape")
    cam_data = camera_obj.data
    cam_data.type = "PERSP"
    cam_data.sensor_fit = DEFAULT_SENSOR_FIT
    if shape == "A":
        camera_obj.location = params["location"]
        camera_obj.rotation_mode = "XYZ"
        if params.get("rotation_euler") is not None:
            camera_obj.rotation_euler = params["rotation_euler"]
        else:
            quat = Quaternion(params["rotation_quaternion"]).normalized()
            camera_obj.rotation_mode = "QUATERNION"
            camera_obj.rotation_quaternion = quat
        cam_data.lens = float(params["focal_length_mm"])
        cam_data.sensor_width = float(params["sensor_width_mm"])
        cam_data.shift_x = float(params["shift_x"])
        cam_data.shift_y = float(params["shift_y"])
        if scene is not None and params.get("render"):
            scene.render.resolution_x = params["render"]["width"]
            scene.render.resolution_y = params["render"]["height"]
            scene.render.resolution_percentage = 100
    elif shape == "B":
        width, height = params["resolution"]
        intr = params["intrinsics_px"]
        sensor = float(params["sensor_width_mm"])
        cam_data.sensor_width = sensor
        cam_data.lens = intr["fx"] * sensor / width
        cam_data.shift_x = 0.5 - intr["cx"] / width
        cam_data.shift_y = (intr["cy"] - height * 0.5) / width
    else:
        raise ValueError(f"apply_camera_params: unknown params shape {shape!r}")


def create_camera_from_params(params, scene, name="EstimatedCamera"):
    """Create a camera from full-pose (shape A) params, or correct an existing one.

    Shape A: creates a new camera object/data named `name`, applies the
    params, links it to `scene` and makes it scene.camera.
    Shape B: intrinsics-only params cannot define a pose, so an existing
    camera is required; the first match (scene.camera or first CAMERA object)
    is corrected and returned.

    Returns:
        The bpy camera object (new for shape A, existing for shape B).

    Raises:
        ValueError: shape B with no camera in the scene, or unknown shape.
    """
    if params.get("shape") == "B":
        cam = find_camera(scene)
        if cam is None:
            raise ValueError(
                "shape B (intrinsics-only) params require an existing camera "
                "in the scene; none found")
        apply_camera_params(cam, params, scene)
        if scene.camera is None:
            scene.camera = cam
        return cam
    if params.get("shape") != "A":
        raise ValueError(f"create_camera_from_params: unknown params shape "
                         f"{params.get('shape')!r}")
    cam_data = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam)
    apply_camera_params(cam, params, scene)
    scene.camera = cam
    return cam


def blender_camera_intrinsics(camera_obj, scene=None):
    """Pixel intrinsics of a Blender camera, derived from Blender's own math.

    Projects the optical axis and two small off-axis points through
    ``world_to_camera_view``, so the values match what Blender renders
    (including any sensor fit / shift convention).

    Args:
        camera_obj: the bpy camera object.
        scene: the scene for render settings; defaults to bpy.context.scene.

    Returns:
        dict with fx_px, fy_px, cx_px, cy_px (principal point in pixels,
        top-left origin), fov_x_deg, fov_y_deg.

    Raises:
        ValueError: the camera projection is degenerate (points behind it).
    """
    if scene is None:
        scene = bpy.context.scene
    bpy.context.view_layer.update()
    width = scene.render.resolution_x * scene.render.resolution_percentage / 100.0
    height = scene.render.resolution_y * scene.render.resolution_percentage / 100.0
    matrix = camera_obj.matrix_world
    axis = world_to_camera_view(scene, camera_obj, matrix @ Vector((0.0, 0.0, -1.0)))
    off_x = world_to_camera_view(scene, camera_obj, matrix @ Vector((0.25, 0.0, -1.0)))
    off_y = world_to_camera_view(scene, camera_obj, matrix @ Vector((0.0, 0.25, -1.0)))
    fx = (off_x.x - axis.x) * width / 0.25
    fy = (off_y.y - axis.y) * height / 0.25
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"degenerate camera projection for {camera_obj.name!r}")
    return {
        "fx_px": fx,
        "fy_px": fy,
        "cx_px": axis.x * width,
        "cy_px": (1.0 - axis.y) * height,
        "fov_x_deg": math.degrees(2.0 * math.atan(0.5 * width / fx)),
        "fov_y_deg": math.degrees(2.0 * math.atan(0.5 * height / fy)),
    }