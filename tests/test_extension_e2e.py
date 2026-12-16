"""Headless end-to-end test of the SingleView extension.

Runs the run_moge2 operator against a sample image with a torch+moge venv
as runtime and checks the camera was corrected and a backdrop plate added
at the predicted metric depth.

Assets (runtime venv + MoGe-2 weights + sample image): override with
SINGLEVIEW_TEST_VENV / SINGLEVIEW_TEST_WEIGHTS / SINGLEVIEW_TEST_IMAGE;
the defaults are the singleView2cam project checkout this extension is
developed in (<project>/.venv, <project>/models/microsoft_moge-2-vitl,
<project>/data/samples/04_BunnyCake.jpg). When an asset is missing the
test SKIPS cleanly (exit 0) - the asserts below are tied to the default
sample image's known values, so a custom image must match them.

    blender --background --python-exit-code 1 --python tests/test_extension_e2e.py
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # extension root

import bpy  # noqa: E402

# Assets: env overrides, else the singleView2cam project checkout (the
# extension root sits at <project>/extension/singleview when developed in
# it), else SKIP. The weights are ~1.3 GB - not shipped with the repo.
PROJECT = REPO.parents[1] if len(REPO.parents) > 1 else REPO


def _asset(env_name, default):
    value = os.environ.get(env_name)
    return Path(value) if value else default


VENV = _asset("SINGLEVIEW_TEST_VENV", PROJECT / ".venv")
# The weights file carries the original model name (runtime.WEIGHTS_FILENAME).
WEIGHTS = _asset("SINGLEVIEW_TEST_WEIGHTS",
                 PROJECT / "models" / "microsoft_moge-2-vitl" / "moge-2-vitl.pt")
IMAGE = _asset("SINGLEVIEW_TEST_IMAGE",
               PROJECT / "data" / "samples" / "04_BunnyCake.jpg")
_missing = [str(p) for p in (VENV, WEIGHTS, IMAGE) if not p.exists()]
if _missing:
    print(f"EXT E2E SKIPPED - missing assets: {_missing}")
    print("Set SINGLEVIEW_TEST_VENV / SINGLEVIEW_TEST_WEIGHTS / "
          "SINGLEVIEW_TEST_IMAGE (torch+moge venv, MoGe-2 weights, and the "
          "sample image the asserts below expect)")
    raise SystemExit(0)

# If the extension is already installed+enabled (userprefs), Blender has
# registered it at startup under bl_ext.user_default.singleview; only
# fall back to a manual import when it is absent. NB: check a class that
# really exists - a stale name here double-loads the addon (registered as
# both bl_ext... and bare module) and shutdown then double-unregisters.
# Check an OPERATOR class: panels may be consolidated into built-in panels
# (draw callbacks appended to DATA_PT_camera_background_image) and removed.
if hasattr(bpy.types, "SINGLEVIEW_OT_run_moge2"):
    mod_name = "bl_ext.user_default.singleview"
else:
    sys.path.insert(0, str(REPO.parent))
    import singleview  # noqa: E402,F401
    bpy.ops.preferences.addon_enable(module="singleview")
    mod_name = "singleview"
prefs = bpy.context.preferences.addons[mod_name].preferences
prefs.runtime_dir = str(VENV)
prefs.weights_path = str(WEIGHTS)

# Icon hygiene: headless runs never draw panels, so an icon removed from
# Blender's enum (FULLSCREEN is gone in 5.3) only explodes in the GUI, where
# it kills the whole panel draw. Scan the extension source and validate
# every icon against THIS build instead.
import re  # noqa: E402

_icon_param = bpy.types.UILayout.bl_rna.functions["operator"].parameters["icon"]
_icon_enum = {e.identifier
              for e in (_icon_param.enum_items_static or _icon_param.enum_items)}
_used_icons = set()
for _py in REPO.rglob("*.py"):
    if REPO / "tests" in _py.parents:
        continue  # test sources are not extension code
    _text = _py.read_text(encoding="utf-8")
    _used_icons.update(re.findall(r'icon\s*=\s*"([A-Z0-9_]+)"', _text))
    _used_icons.update(re.findall(r'bl_icon\s*=\s*"([A-Z0-9_]+)"', _text))
_unknown_icons = _used_icons - _icon_enum
assert not _unknown_icons, f"unknown icons for this Blender build: {_unknown_icons}"

import importlib  # noqa: E402

moge_scene = importlib.import_module(f"{mod_name}.moge_scene")
runtime_mod = importlib.import_module(f"{mod_name}.runtime")
tasks_mod = importlib.import_module(f"{mod_name}.tasks")

image = IMAGE
wm = bpy.context.window_manager

import time  # noqa: E402


def wait_for_task(label, expect="done", timeout=900):
    """Wait for the running background task to finish. Headless Blender
    never runs bpy.app.timers, so the pump is driven manually on this
    (main) thread - exactly the code path the GUI timer would take."""
    t0 = time.time()
    while wm.singleview_task_running:
        tasks_mod.pump()
        time.sleep(0.05)
        if time.time() - t0 > timeout:
            raise AssertionError(f"{label}: task did not finish within {timeout}s")
    terminal = tasks_mod.last()
    assert terminal is not None and terminal[0] == expect, \
        f"{label}: expected {expect}, got {terminal}"

# Empty field with no Image Editor open: clean cancel, not an AttributeError.
try:
    bpy.ops.singleview.run_moge2(image_path="")
    raise AssertionError("empty image path should cancel")
except RuntimeError:
    pass  # operator reported an ERROR, which raises when called from a script

# Setup is async: FINISHED means the worker thread started; the test pumps
# the queue-drain timer manually (see wait_for_task).
rc = bpy.ops.singleview.run_moge2(image_path=str(image), add_plate=True)
assert rc == {"FINISHED"}, rc
wait_for_task("setup")

cam = bpy.context.scene.camera
assert cam is not None, "no scene camera after setup"
# BunnyCake: fx_px 1137.38 at W=547 -> lens = 1137.38 * 36 / 547
assert abs(cam.data.lens - 1137.38 * 36 / 547) < 0.01, cam.data.lens
assert abs(cam.data.shift_x) < 1e-6 and abs(cam.data.shift_y) < 1e-6

backdrop = [o for o in bpy.context.scene.objects if o.name.startswith("Backdrop_")]
assert backdrop, "no backdrop plate created"
plane = backdrop[0]
assert plane.parent is cam, "backdrop not parented to the camera"
# median depth 1.92 m; frustum half extents 0.4624 x 0.6770 m
assert abs(plane.location.z + 1.92) < 0.01, plane.location.z
assert abs(plane.scale.x - 0.9248) < 0.01 and abs(plane.scale.y - 1.354) < 0.01, plane.scale

# Depth published next to the image (colorized png + raw npy) and staged as
# camera background images: photo first, depth second.
depth_file = image.parent / f"{image.stem}_depth.png"
depth_npy = image.parent / f"{image.stem}_depth.npy"
assert depth_file.is_file(), depth_file
assert depth_npy.is_file(), depth_npy
import numpy as np

depth_arr = np.load(depth_npy)
assert depth_arr.ndim == 2 and depth_arr.size == 547 * 800, depth_arr.shape
bgc = bpy.context.scene.camera.data.background_images
assert len(bgc) == 2, len(bgc)
assert Path(bgc[0].image.filepath).name == image.name, bgc[0].image.filepath
assert Path(bgc[1].image.filepath).name == depth_file.name, bgc[1].image.filepath
# The depth entry starts HIDDEN (show checkbox off): the depth PNG is opaque
# and would cover the photo otherwise.
assert bgc[1].show_background_image is False, "depth bg should start hidden"

# Packed datablock: same image packed into the .blend, referenced by name.
# The extension must unpack it to a temp file for the worker.
import tempfile  # noqa: E402

db = bpy.data.images.load(str(image), check_existing=False)
db.name = "E2EPacked"
db.pack()
rc = bpy.ops.singleview.run_moge2(image_path="E2EPacked")
assert rc == {"FINISHED"}, rc
wait_for_task("setup packed")
unpacked = Path(tempfile.gettempdir()) / "singleview_unpack" / "E2EPacked_moge2" / "camera_params.json"
assert unpacked.exists(), unpacked

# Worker phase timings ride along in camera_params.json.
raw_packed = json.loads(unpacked.read_text(encoding="utf-8"))
assert raw_packed["timings"]["total_seconds"] > 0, raw_packed["timings"]
assert {"imports_seconds", "model_load_seconds",
        "inference_seconds"} <= set(raw_packed["timings"]), raw_packed["timings"]
# Device choice: the default "auto" was resolved by the worker to a real one.
assert prefs.device == "auto", prefs.device
assert raw_packed["device"] in ("cuda", "cpu"), raw_packed["device"]

# Correct camera from JSON: re-apply the file the setup just wrote, via the
# operator argument and via the panel's scene field.
rc = bpy.ops.singleview.apply_camera_params(json_path=str(unpacked))
assert rc == {"FINISHED"}, rc
assert abs(cam.data.lens - 1137.38 * 36 / 547) < 0.01, cam.data.lens
bpy.context.scene.singleview_json_path = str(unpacked)
rc = bpy.ops.singleview.apply_camera_params()
assert rc == {"FINISHED"}, rc
# Called bare with no field: auto-derives <stem>_moge2/camera_params.json
# from the first enabled background image (the name works by itself).
bpy.context.scene.singleview_json_path = ""
rc = bpy.ops.singleview.apply_camera_params()
assert rc == {"FINISHED"}, rc
assert abs(cam.data.lens - 1137.38 * 36 / 547) < 0.01, cam.data.lens

# Empty field falls back to the first *enabled* camera background image.
bgc.clear()
bg_item = bgc.new()
bg_item.show_background_image = True
db3 = bpy.data.images.load(str(image), check_existing=False)
db3.name = "BgFallback"
bg_item.image = db3
rc = bpy.ops.singleview.run_moge2(image_path="")
assert rc == {"FINISHED"}, rc
wait_for_task("setup fallback")

# Default runs add no backdrop plate (it is opt-in via add_plate=).
backdrops = [o for o in bpy.context.scene.objects if o.name.startswith("Backdrop_")]
assert len(backdrops) == 1, [o.name for o in backdrops]

# Match scene resolution to image: empty field -> first enabled bg image.
rc = bpy.ops.singleview.set_resolution()
assert rc == {"FINISHED"}, rc
assert (bpy.context.scene.render.resolution_x,
        bpy.context.scene.render.resolution_y) == (547, 800), (
    bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y)

# Fit resolution to image ratio: keep the scene's largest dimension and match
# the image aspect (547x800 = 0.68375) - a 'FIT' background image then fills
# the frame, so reconstruct matches the photo instead of behaving like CROP.
scene_r = bpy.context.scene.render
scene_r.resolution_x, scene_r.resolution_y = 1920, 1080
rc = bpy.ops.singleview.fit_resolution()
assert rc == {"FINISHED"}, rc
assert (scene_r.resolution_x, scene_r.resolution_y) == (1920, 2808), (
    scene_r.resolution_x, scene_r.resolution_y)
scene_r.resolution_x, scene_r.resolution_y = 1080, 1920
rc = bpy.ops.singleview.fit_resolution()
assert rc == {"FINISHED"}, rc
assert (scene_r.resolution_x, scene_r.resolution_y) == (1313, 1920), (
    scene_r.resolution_x, scene_r.resolution_y)

# Reconstruct mesh from depth: empty field derives the MoGe folder from
# the first enabled background image (reconstruct_from_depth.py).
rc = bpy.ops.singleview.reconstruct()
assert rc == {"FINISHED"}, rc
recon = bpy.data.objects.get("MoGeRecon")
assert recon is not None, "no MoGeRecon object"
assert recon.parent is bpy.context.scene.camera, "recon not camera-locked"
assert len(recon.data.vertices) > 0, "empty recon mesh"
assert recon.data.materials, "photo material missing"
# Idempotent: a second run replaces instead of duplicating.
rc = bpy.ops.singleview.reconstruct()
assert rc == {"FINISHED"}, rc
assert len(bpy.data.collections["MoGeRecon"].objects) == 1
# A folder without depth.npy cancels cleanly.
try:
    bpy.ops.singleview.reconstruct(moge_dir=str(REPO / "nowhere"))
    raise AssertionError("missing depth.npy should cancel")
except RuntimeError:
    pass

# The published depth map works as the reconstruction source too: with the
# photo entry DISABLED and only the depth image enabled, the _depth image
# maps to the photo's <stem>_moge2 run folder (owner: reconstruct must be
# active when the first image is disabled).
bgc.clear()
d_item = bgc.new()
d_item.show_background_image = True
d_item.image = bpy.data.images.load(str(depth_file), check_existing=True)
assert moge_scene.default_moge_dir(bpy.context.scene) == \
    image.parent / f"{image.stem}_moge2"
rc = bpy.ops.singleview.reconstruct()
assert rc == {"FINISHED"}, rc
# Restore the staged state (photo first, depth second hidden) for the
# cancel tests below.
bgc.clear()
p_item = bgc.new()
p_item.show_background_image = True
p_item.image = db3
d_item2 = bgc.new()
d_item2.show_background_image = False
d_item2.image = bpy.data.images.load(str(depth_file), check_existing=True)

# --- background task manager plumbing ------------------------------------
# Synthetic task: progress -> done; the status lands in the WindowManager
# properties, and a second start while busy is rejected.
def _fake_work(report, cancel_event):
    report(0.5, "Halfway")
    return "fake done"


assert tasks_mod.start("fake", _fake_work)
wait_for_task("fake")
assert tasks_mod.last() == ("done", "fake done")
assert wm.singleview_task_status == "fake done"
assert wm.singleview_task_progress == 1.0


def _slow_work(report, cancel_event):
    for _ in range(120):
        if cancel_event.is_set():
            raise runtime_mod.Cancelled("terminated by user")
        time.sleep(0.05)
    return "slow done"


assert tasks_mod.start("slow", _slow_work)
assert not tasks_mod.start("second", _fake_work)  # one task at a time
tasks_mod.cancel()
wait_for_task("slow cancel", expect="cancelled")
assert wm.singleview_task_status == "Cancelled by user"
assert wm.singleview_task_progress == 0.0

# Real cooperative cancel: start a setup, cancel while the MoGe-2 inference
# runs; the child is terminated and the task ends "cancelled". The operator
# also refuses to start a second task while one is running.
rc = bpy.ops.singleview.run_moge2(image_path="")
assert rc == {"FINISHED"}, rc
tasks_mod.cancel()
try:
    bpy.ops.singleview.run_moge2(image_path="")
    raise AssertionError("second setup while busy should cancel")
except RuntimeError:
    pass
wait_for_task("setup cancel", expect="cancelled")

# A disabled background image does not count.
bgc.clear()
off_item = bgc.new()
off_item.image = db3
off_item.show_background_image = False
try:
    bpy.ops.singleview.run_moge2(image_path="")
    raise AssertionError("disabled background image should cancel")
except RuntimeError:
    pass

# Datablock whose source file vanished: pixels still in memory are rescued
# to a temp PNG instead of failing with "neither packed nor on disk".
import shutil  # noqa: E402

tmp_img = Path(tempfile.gettempdir()) / "sv2c_missing_src.jpg"
shutil.copy(image, tmp_img)
db4 = bpy.data.images.load(str(tmp_img), check_existing=False)
# The pixels getter is lazy: len() forces the load, a bare assignment does not.
assert len(db4.pixels) == db4.size[0] * db4.size[1] * 4
tmp_img.unlink()
assert db4.has_data, "pixels must survive deletion of the source file"
unpacked4, _ = moge_scene.unpack_image(db4.name)
assert unpacked4.exists() and unpacked4.suffix == ".png", unpacked4
# Content survives the rescue: same resolution, similar brightness.
rescued = bpy.data.images.load(str(unpacked4), check_existing=False)
assert rescued.size[:] == db4.size[:], (rescued.size[:], db4.size[:])
src_mean = sum(db4.pixels[::4001]) / len(db4.pixels[::4001])
res_mean = sum(rescued.pixels[::4001]) / len(rescued.pixels[::4001])
assert abs(src_mean - res_mean) < 0.1, (src_mean, res_mean)
bpy.data.images.remove(rescued)
bpy.data.images.remove(db4)

# --- unpack name normalization: junk suffixes must not reach the temp file ---
db2 = bpy.data.images.load(str(image), check_existing=False)
db2.pack()  # from the real file; rename only afterwards
db2.name = "weird.jpg.fspy"
db2.filepath_raw = str(REPO / "nowhere" / "weird.jpg.fspy")
unpacked_path, _ = moge_scene.unpack_image("weird.jpg.fspy")
assert unpacked_path.name == "weird.jpg", unpacked_path.name
bpy.data.images.remove(db2)

# The pip fallback must never rely on sys.executable inside Blender (builds
# differ - some return blender.exe): a venv-capable interpreter must be
# resolvable, e.g. Blender's bundled python under sys.prefix/bin.
base_py = runtime_mod.base_python()
assert base_py, "no venv-capable Python resolvable for the pip fallback"
assert runtime_mod._can_create_venvs(base_py), base_py

# --- weights provisioning: model-name file, folder README, legacy migration ---
wtmp = Path(tempfile.gettempdir()) / "singleview_weights_test"
shutil.rmtree(wtmp, ignore_errors=True)
wtmp.mkdir()
(wtmp / "model.pt").write_bytes(b"x" * 16)  # legacy-provisioned name


class _FakePrefs:
    weights_path = str(wtmp / "model.pt")


fake = _FakePrefs()
runtime_mod.migrate_legacy_weights(fake)
assert (wtmp / runtime_mod.WEIGHTS_FILENAME).is_file(), "legacy name not migrated"
assert not (wtmp / "model.pt").exists()
assert fake.weights_path.endswith(runtime_mod.WEIGHTS_FILENAME), fake.weights_path
runtime_mod.ensure_weights_readme(wtmp / runtime_mod.WEIGHTS_FILENAME)
readme = (wtmp / "README.md").read_text(encoding="utf-8")
assert runtime_mod.MODEL_CARD_URL in readme and "CC BY-NC-SA" in readme, readme
shutil.rmtree(wtmp, ignore_errors=True)

# --- subprocess capture survives non-UTF-8 child output (codepage bytes) ---
# NB: sys.executable inside Blender is NOT a reliable interpreter (Blender
# builds differ - some return blender.exe); always use the runtime venv python.
import subprocess  # noqa: E402

poison_python = str(runtime_mod.runtime_python(Path(prefs.runtime_dir)))
poison = [poison_python, "-c", "import sys; sys.stdout.buffer.write(bytes([0x81, 0xcb]))"]
rc, out, _ = runtime_mod.run_capture(poison, 60)
assert rc == 0 and out == "\ufffd\ufffd", repr(out)
try:
    old = subprocess.run(poison, capture_output=True, text=True, timeout=60)
    assert old.stdout != out, "old text=True path should not preserve the bytes"
except UnicodeDecodeError:
    pass  # dies outright on some locales instead of losing the output

# --- worker image I/O survives non-ASCII paths: cv2.imread/imwrite fail on
# Windows ANSI codepage paths (e.g. "Лестницы 200110"); the worker must use
# read_bytes/imdecode + imencode/write_bytes instead.
cyr_dir = Path(tempfile.gettempdir()) / "Лестницы 200110"
cyr_dir.mkdir(parents=True, exist_ok=True)
cyr_img = cyr_dir / "образ.jpg"
cyr_depth = cyr_dir / "глубина.png"
shutil.copy(image, cyr_img)
cyr_code = (
    "import os, sys\n"
    "from pathlib import Path\n"
    f"sys.path.insert(0, r'{moge_scene._WORKER.parent}')\n"
    "import numpy as np, torch, moge_worker\n"
    f"t = moge_worker.load_image_tensor(Path(r'{cyr_img}'), torch.device('cpu'))\n"
    "assert t.shape[0] == 3, t.shape\n"
    f"moge_worker.save_depth_png(np.zeros((8, 8), dtype=np.float32), Path(r'{cyr_depth}'))\n"
    f"assert os.path.exists(r'{cyr_depth}'), 'depth png missing'\n"
    "print('CYR_OK', tuple(t.shape))\n"
)
rc, out, err = runtime_mod.run_capture([poison_python, "-c", cyr_code], 300)
assert rc == 0 and "CYR_OK" in out, (rc, out[-400:], err[-400:])

print("EXT E2E PASSED")