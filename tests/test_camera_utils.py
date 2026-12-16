"""Headless tests for camera_utils.py (extension code) + the parent
project's scripts/camera_to_blender.py CLI (when present).

Run with (exit code 1 on failure):
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" \
        --background --python-exit-code 1 --python tests/test_camera_utils.py

The tests ship with the extension; the MoGe-2 sample params they use are
NOT (they live in the singleView2cam project checkout) - override with
SINGLEVIEW_TEST_SAMPLE_B. Missing sample / CLI are SKIPPED, not failed.

Plain asserts only (Blender's bundled Python has no pytest).

Blender shift convention verified empirically on Blender 5.3 (Cycles renders of
a sphere on the optical axis + view_frame/world_to_camera_view probes):
    sensor_fit='HORIZONTAL', sensor_width S, lens L, render WxH:
        fx_px = fy_px = L * W / S
        cx_px = W * (0.5 - shift_x)
        cy_px = H * 0.5 + shift_y * W        (rows measured from the TOP)
Inverting for intrinsics-only (MoGe-2) params:
        L = fx_px * S / W
        shift_x = 0.5 - cx_px / W
        shift_y = (cy_px - H * 0.5) / W
"""
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # extension root
PROJECT = REPO.parents[1] if len(REPO.parents) > 1 else REPO
for p in (REPO, PROJECT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bpy  # noqa: E402
from mathutils import Euler, Quaternion, Vector  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402

from camera_utils import (  # noqa: E402
    apply_camera_params,
    blender_camera_intrinsics,
    create_camera_from_params,
    find_camera,
    load_camera_params,
)
try:
    from camera_to_blender import parse_args  # noqa: E402
    HAVE_C2B = True
except ImportError:
    HAVE_C2B = False  # the CLI script lives in the parent project repo

SAMPLE_B = Path(os.environ.get(
    "SINGLEVIEW_TEST_SAMPLE_B",
    PROJECT / "data" / "samples" / "04_BunnyCake_moge2" / "camera_params.json"))
FIXTURE_A = REPO / "tests" / "fixtures" / "shape_a_full.json"  # shipped

FAILURES = []


def new_scene(name):
    """Fresh empty scene so tests do not leak state into each other."""
    return bpy.data.scenes.new(name)


def drop_scene(scene):
    bpy.data.scenes.remove(scene)


def max_mat_diff(a, b):
    """Largest absolute element difference between two 3x3 matrices."""
    return max(abs(a[i][j] - b[i][j]) for i in range(3) for j in range(3))


# ---------------------------------------------------------------- shape A

def shape_a_params():
    """Synthetic full-pose (shape A) params dict, in load_camera_params output form."""
    return {
        "shape": "A",
        "location": [2.15, -1.83, 1.72],
        "rotation_euler": [1.24, 0.05, -2.31],
        "rotation_quaternion": None,
        "focal_length_mm": 42.5,
        "sensor_width_mm": 36.0,
        "shift_x": 0.02,
        "shift_y": -0.05,
        "render": {"width": 1024, "height": 1024},
    }


def test_shape_a_round_trip():
    """Create camera from shape A params; pose/lens/sensor/shifts and intrinsics round-trip."""
    scene = new_scene("tA")
    try:
        params = shape_a_params()
        cam = create_camera_from_params(params, scene, name="RoundTrip")
        assert cam.name == "RoundTrip"
        assert scene.camera is cam

        assert max(abs(cam.location[i] - params["location"][i]) for i in range(3)) < 1e-6
        # matrix_basis is the live local matrix (matrix_world needs a depsgraph
        # update of the owning scene, which a side scene does not get)
        expected_rot = Euler(params["rotation_euler"]).to_matrix()
        assert max_mat_diff(cam.matrix_basis.to_3x3(), expected_rot) < 1e-5

        cd = cam.data
        assert cd.type == "PERSP"
        assert abs(cd.lens - 42.5) < 1e-6
        assert abs(cd.sensor_width - 36.0) < 1e-6
        assert cd.sensor_fit == "HORIZONTAL"
        assert abs(cd.shift_x - 0.02) < 1e-6
        assert abs(cd.shift_y + 0.05) < 1e-6
        assert scene.render.resolution_x == 1024 and scene.render.resolution_y == 1024

        # intended intrinsics under the verified Blender convention
        W, H = 1024, 1024
        fx = 42.5 * W / 36.0
        want = {"fx_px": fx, "fy_px": fx,
                "cx_px": W * (0.5 - 0.02), "cy_px": H * 0.5 + (-0.05) * W}
        got = blender_camera_intrinsics(cam, scene)
        for key, expected in want.items():
            assert abs(got[key] - expected) < 1e-3, (key, got[key], expected)
        # FOV cross-check against the lens/sensor closed form
        assert abs(got["fov_x_deg"] - math.degrees(2 * math.atan(36.0 / (2 * 42.5)))) < 1e-3
        assert abs(got["fov_y_deg"] - math.degrees(2 * math.atan(36.0 / (2 * 42.5)))) < 1e-3
    finally:
        drop_scene(scene)


def test_shape_a_quaternion_fallback():
    """Shape A with only rotation_quaternion (wxyz) still sets the pose."""
    scene = new_scene("tAq")
    try:
        q = Euler((0.3, -0.4, 0.5)).to_quaternion()
        params = shape_a_params()
        params["rotation_euler"] = None
        params["rotation_quaternion"] = [q.w, q.x, q.y, q.z]
        cam = create_camera_from_params(params, scene)
        expected_rot = q.to_matrix()
        assert max_mat_diff(cam.matrix_basis.to_3x3(), expected_rot) < 1e-5
    finally:
        drop_scene(scene)


# ---------------------------------------------------------------- shape B

def test_shape_b_real_sample():
    """MoGe-2 JSON (intrinsics only) corrects lens/shifts, pose and resolution untouched."""
    scene = new_scene("tB")
    try:
        params = load_camera_params(SAMPLE_B)
        assert params["shape"] == "B"
        W, H = params["resolution"]
        assert (W, H) == (547, 800)

        cam_data = bpy.data.cameras.new("PoseCam")
        cam = bpy.data.objects.new("PoseCam", cam_data)
        scene.collection.objects.link(cam)
        cam.location = (1.0, 2.0, 3.0)
        cam.rotation_euler = (0.3, -0.4, 0.5)
        scene.camera = cam
        scene.render.resolution_x = W
        scene.render.resolution_y = H
        pose_before = (tuple(cam.location), cam.matrix_basis.to_3x3().copy())

        apply_camera_params(cam, params, scene)

        # pose unchanged
        assert tuple(cam.location) == pose_before[0]
        assert max_mat_diff(cam.matrix_basis.to_3x3(), pose_before[1]) < 1e-6
        # resolution untouched
        assert scene.render.resolution_x == W and scene.render.resolution_y == H
        # intrinsics as computed from the sample
        fx_px = params["intrinsics_px"]["fx"]
        cx_px = params["intrinsics_px"]["cx"]
        cy_px = params["intrinsics_px"]["cy"]
        S = 36.0
        assert cam.data.sensor_fit == "HORIZONTAL"
        assert abs(cam.data.sensor_width - S) < 1e-9
        assert abs(cam.data.lens - fx_px * S / W) < 1e-4
        assert abs(cam.data.shift_x - (0.5 - cx_px / W)) < 1e-6
        assert abs(cam.data.shift_y - ((cy_px - H * 0.5) / W)) < 1e-6

        got = blender_camera_intrinsics(cam, scene)
        assert abs(got["fx_px"] - fx_px) < 1e-3
        assert abs(got["cx_px"] - cx_px) < 1e-3
        assert abs(got["cy_px"] - cy_px) < 1e-3
    finally:
        drop_scene(scene)


def test_shape_b_offcenter_round_trip():
    """Off-center principal point: apply then re-derive intrinsics (pins shift signs)."""
    scene = new_scene("tB2")
    try:
        W, H = 800, 600
        fx = fy = 1000.0
        cx, cy = 300.0, 500.0
        params = {
            "shape": "B",
            "resolution": [W, H],
            "intrinsics_px": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
            "intrinsics": None,
            "sensor_width_mm": 36.0,
        }
        cam_data = bpy.data.cameras.new("B2")
        cam = bpy.data.objects.new("B2", cam_data)
        scene.collection.objects.link(cam)
        scene.camera = cam
        scene.render.resolution_x = W
        scene.render.resolution_y = H
        apply_camera_params(cam, params, scene)

        S = 36.0
        assert abs(cam.data.lens - fx * S / W) < 1e-4          # 45.0
        assert abs(cam.data.shift_x - (0.5 - cx / W)) < 1e-6    # 0.125
        assert abs(cam.data.shift_y - ((cy - H * 0.5) / W)) < 1e-6  # 0.25

        got = blender_camera_intrinsics(cam, scene)
        assert abs(got["fx_px"] - fx) < 1e-3
        assert abs(got["fy_px"] - fy) < 1e-3
        assert abs(got["cx_px"] - cx) < 1e-3
        assert abs(got["cy_px"] - cy) < 1e-3
    finally:
        drop_scene(scene)


def test_shape_b_create_requires_existing_camera():
    """create_camera_from_params with shape B and no camera in scene: clear error."""
    scene = new_scene("tB3")
    try:
        params = load_camera_params(SAMPLE_B)
        try:
            create_camera_from_params(params, scene)
        except ValueError as exc:
            assert "existing camera" in str(exc)
        else:
            raise AssertionError("expected ValueError for shape B without a camera")
    finally:
        drop_scene(scene)


# ------------------------------------------------- shift convention probe

def test_shift_convention():
    """The convention discovered by probe (and confirmed against Cycles renders)."""
    scene = new_scene("tConv")
    try:
        sx, sy = 0.1, 0.2
        W, H = 96, 64
        params = shape_a_params()
        params["shift_x"] = sx
        params["shift_y"] = sy
        params["render"] = {"width": W, "height": H}
        cam = create_camera_from_params(params, scene)
        bpy.context.view_layer.update()

        # optical axis must project to (cx, cy) under the documented convention
        cx = W * (0.5 - sx)   # 38.4
        cy = H * 0.5 + sy * W  # 51.2 (rows from top)
        ndc = world_to_camera_view(scene, cam, cam.matrix_world @ Vector((0, 0, -1)))
        assert abs(ndc.x * W - cx) < 1e-3
        assert abs((1.0 - ndc.y) * H - cy) < 1e-3

        got = blender_camera_intrinsics(cam, scene)
        assert abs(got["cx_px"] - cx) < 1e-3
        assert abs(got["cy_px"] - cy) < 1e-3
        # the naive per-axis guess (cy = H*(0.5+sy) = 44.8) must NOT hold
        assert abs(got["cy_px"] - H * (0.5 + sy)) > 1.0
    finally:
        drop_scene(scene)


# ------------------------------------------------------- loader / CLI paths

def test_load_errors():
    """Missing file and unrecognized shape raise clear errors."""
    import tempfile
    try:
        load_camera_params(REPO / "does_not_exist.json")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected FileNotFoundError for missing params file")

    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "bad.json"
        bad.write_text('{"hello": "world"}')
        try:
            load_camera_params(bad)
        except ValueError as exc:
            assert "shape" in str(exc)
        else:
            raise AssertionError("expected ValueError for unknown JSON shape")


def test_load_fixture_a():
    """Fixture shape A file parses with the expected normalized fields."""
    params = load_camera_params(FIXTURE_A)
    assert params["shape"] == "A"
    assert params["focal_length_mm"] == 42.5
    assert params["render"] == {"width": 1024, "height": 1024}


def test_cli_parse_args():
    """CLI argument parsing via direct function calls."""
    args = parse_args(["p.json"])
    assert args.params == "p.json" and args.camera is None and args.create is False
    args = parse_args(["p.json", "--camera", "Foo", "--create"])
    assert args.params == "p.json" and args.camera == "Foo" and args.create is True


def test_find_camera():
    """find_camera resolves by name, then scene.camera, then first camera object."""
    scene = new_scene("tFind")
    try:
        assert find_camera(scene) is None
        cd = bpy.data.cameras.new("Only")
        cam = bpy.data.objects.new("Only", cd)
        scene.collection.objects.link(cam)
        assert find_camera(scene) is cam
        assert find_camera(scene, "Only") is cam
        assert find_camera(scene, "Nope") is None
    finally:
        drop_scene(scene)


TESTS = [
    test_shape_a_round_trip,
    test_shape_a_quaternion_fallback,
    test_shape_b_real_sample,
    test_shape_b_offcenter_round_trip,
    test_shape_b_create_requires_existing_camera,
    test_shift_convention,
    test_load_errors,
    test_load_fixture_a,
    test_cli_parse_args,
    test_find_camera,
]

# Shared-but-not-shipped assets: skip instead of failing.
if not SAMPLE_B.is_file():
    test_shape_b_real_sample._skip_reason = f"sample missing: {SAMPLE_B}"
    test_shape_b_create_requires_existing_camera._skip_reason = \
        f"sample missing: {SAMPLE_B}"
if not HAVE_C2B:
    test_cli_parse_args._skip_reason = "camera_to_blender.py not available"


def main():
    passed = skipped = 0
    for fn in TESTS:
        reason = getattr(fn, "_skip_reason", None)
        if reason:
            skipped += 1
            print(f"SKIP {fn.__name__}: {reason}")
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - test harness reports and continues
            FAILURES.append((fn.__name__, exc))
            print(f"FAIL {fn.__name__}: {exc!r}")
        else:
            passed += 1
            print(f"ok   {fn.__name__}")
    if FAILURES:
        raise RuntimeError(f"{len(FAILURES)} test(s) failed")
    tail = f", {skipped} skipped" if skipped else ""
    print(f"ALL TESTS PASSED ({passed}{tail})")


main()