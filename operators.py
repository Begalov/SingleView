"""All SingleView operators + the small helpers they share.

Operators never do blocking work on the main thread: long operations run as
background tasks (tasks.py) whose bpy work happens in the timer-driven
finish callback. _safe_operator guarantees no raw traceback ever escapes a
button.
"""

import functools
import json
import time
from pathlib import Path

import bpy
from bpy.props import BoolProperty, StringProperty

from . import moge_scene
from . import runtime
from . import tasks
from .state import _runtime_probe_cache, _status, addon_prefs, runtime_ok
from .tasks import trace as _trace


def _resolve_image_ref(context, explicit):
    """Image reference from an operator field or the fallback chain: the
    first *enabled* camera background image, then the Image Editor's image.

    Returns None when nothing is available (callers report their own error).
    """
    ref = explicit.strip()
    if ref:
        return ref
    active = (moge_scene.camera_background_image(context.scene)
              or moge_scene.active_image())
    return active.name if active is not None else None


def _safe_operator(fn):
    """Wrap an operator's execute: ANY unexpected exception is traced and
    reported cleanly instead of escaping as a raw traceback from a button.
    (Normal CANCELLED returns and reported errors pass through untouched.)"""

    @functools.wraps(fn)
    def wrapper(self, context):
        try:
            return fn(self, context)
        except Exception as err:
            _trace(f"{self.bl_idname} UNEXPECTED {type(err).__name__}: {err}")
            self.report({"ERROR"}, f"{type(err).__name__}: {err}")
            return {"CANCELLED"}

    return wrapper


def _image_available(context) -> bool:
    """Mirror of the operators' fallback chain, for draw-time gating: the
    active camera's first enabled background image, or an Image Editor
    image (current window first). Poll cannot see operator arguments, so
    gating happens in the panel via row.enabled - scripted explicit-path
    calls are unaffected."""
    if moge_scene.camera_background_image(context.scene) is not None:
        return True
    return moge_scene.active_image() is not None


class SINGLEVIEW_OT_check(bpy.types.Operator):
    bl_idname = "singleview.check"
    bl_label = "Check runtime & weights"
    bl_description = "Probe the configured runtime venv and weights file"

    @_safe_operator
    def execute(self, context):
        prefs = addon_prefs(context)
        t0 = time.perf_counter()
        probe = runtime.probe_runtime(runtime.runtime_python(Path(prefs.runtime_dir)))
        _trace(f"runtime probe: {time.perf_counter() - t0:.1f}s ({probe['detail']})")
        _status["runtime"] = probe["detail"]
        _runtime_probe_cache[prefs.runtime_dir] = probe["ok"]
        weights = Path(prefs.weights_path)
        weights_ok = weights.exists()
        _status["weights"] = (
            f"{weights.name}, {weights.stat().st_size / 1e9:.2f} GB"
            if weights_ok else "missing"
        )
        # Per-item verdicts: the prefs show the combined "Install everything"
        # button only when BOTH are False (fresh machine).
        _status["runtime_ok"] = bool(probe["ok"])
        _status["weights_ok"] = weights_ok
        _status["checked"] = True  # gates Install/Download in the prefs UI
        return {"FINISHED"}


class SINGLEVIEW_OT_install_runtime(bpy.types.Operator):
    bl_idname = "singleview.install_runtime"
    bl_label = "Install runtime (uv/pip)"
    bl_description = "Create a venv with torch + moge (uv when available, pip otherwise)"

    @_safe_operator
    def execute(self, context):
        prefs = addon_prefs(context)
        runtime_dir = prefs.runtime_dir

        def work(report, cancel_event):
            """Worker thread: NO bpy. Provisioning subprocesses; children are
            terminated when cancel_event is set."""
            ok = runtime.install_runtime(
                Path(runtime_dir), report=report, cancel_event=cancel_event,
                device=prefs.device)
            probe = runtime.probe_runtime(runtime.runtime_python(Path(runtime_dir)))
            _status["runtime"] = probe["detail"]
            _runtime_probe_cache[runtime_dir] = ok and probe["ok"]
            if not ok:
                raise RuntimeError("Runtime installation failed, see console")
            return "Runtime installed"

        if not tasks.start("install_runtime", work):
            self.report({"ERROR"}, "Another SingleView task is running")
            return {"CANCELLED"}
        return {"FINISHED"}


class SINGLEVIEW_OT_download_weights(bpy.types.Operator):
    bl_idname = "singleview.download_weights"
    bl_label = "Download weights"
    bl_description = "Fetch the MoGe-2 weights (moge-2-vitl.pt) from Hugging Face"

    @_safe_operator
    def execute(self, context):
        prefs = addon_prefs(context)
        runtime.migrate_legacy_weights(prefs)
        weights = Path(prefs.weights_path)
        if weights.exists() and weights.stat().st_size > 1_000_000_000:
            self.report({"INFO"}, f"Weights already present: {weights}")
            return {"FINISHED"}

        def work(report, cancel_event):
            """Worker thread: NO bpy. Chunked download, cooperative cancel."""
            runtime.download_weights(weights, report=report,
                                     cancel_event=cancel_event)
            _status["weights"] = weights.name
            return f"Weights downloaded to {weights.name}"

        if not tasks.start("download_weights", work):
            self.report({"ERROR"}, "Another SingleView task is running")
            return {"CANCELLED"}
        return {"FINISHED"}


class SINGLEVIEW_OT_setup_all(bpy.types.Operator):
    bl_idname = "singleview.setup_all"
    bl_label = "Install everything"
    bl_description = ("Fresh-machine setup: create the runtime venv AND "
                      "download the weights in one task (each step is "
                      "skipped when already present)")

    @_safe_operator
    def execute(self, context):
        prefs = addon_prefs(context)
        # bpy reads/writes happen on the main thread, before the worker.
        runtime.migrate_legacy_weights(prefs)
        runtime_dir = prefs.runtime_dir
        device = prefs.device
        weights = Path(prefs.weights_path)

        def work(report, cancel_event):
            """Worker thread: NO bpy. Runtime first, then weights; each
            stage maps its own 0..1 progress into its half of the bar."""
            def half(lo, hi):
                def rep(fraction, text):
                    report(lo if fraction is None else lo + (hi - lo) * fraction,
                           text)
                return rep

            ok = runtime.install_runtime(
                Path(runtime_dir), report=half(0.0, 0.5),
                cancel_event=cancel_event, device=device)
            probe = runtime.probe_runtime(runtime.runtime_python(Path(runtime_dir)))
            _status["runtime"] = probe["detail"]
            _status["runtime_ok"] = bool(ok and probe["ok"])
            _runtime_probe_cache[runtime_dir] = _status["runtime_ok"]
            if not ok:
                raise RuntimeError("Runtime installation failed, see console")
            runtime.download_weights(weights, report=half(0.5, 1.0),
                                     cancel_event=cancel_event)
            _status["weights"] = weights.name
            _status["weights_ok"] = (weights.exists()
                                     and weights.stat().st_size > 1_000_000_000)
            return "Runtime + weights ready"

        if not tasks.start("setup_all", work):
            self.report({"ERROR"}, "Another SingleView task is running")
            return {"CANCELLED"}
        return {"FINISHED"}


class SINGLEVIEW_OT_run_moge2(bpy.types.Operator):
    bl_idname = "singleview.run_moge2"
    bl_label = "Run MoGe-2"
    bl_description = ("Estimate camera intrinsics + metric depth from the image "
                      "(MoGe-2), publish depth next to it, and stage photo + "
                      "depth as background images")

    image_path: StringProperty(name="Image", subtype="FILE_PATH")
    add_plate: BoolProperty(
        name="Backdrop plate",
        description="Add an emission backdrop plate at the predicted depth",
        default=False,
    )

    @_safe_operator
    def execute(self, context):
        t_setup = time.perf_counter()
        prefs = addon_prefs(context)
        runtime.migrate_legacy_weights(prefs)
        # The plate is opt-in: operator argument or the panel checkbox.
        plate = bool(self.add_plate
                     or getattr(context.scene, "singleview_add_plate", False))
        ref = _resolve_image_ref(context, self.image_path)
        if ref is None:
            self.report(
                {"ERROR"},
                "Pick an image file, open one in the Image Editor, or add a "
                "camera background image (packed: use the datablock name)",
            )
            return {"CANCELLED"}
        _trace(f"run_moge2: start (image ref {ref!r})")

        # File path, datablock name, or packed datablock (unpacked to temp):
        # bpy access, main thread, before the worker starts.
        try:
            image, image_db = moge_scene.unpack_image(ref)
        except ValueError as err:
            _trace(f"run_moge2: image resolution failed: {err}")
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}

        runtime_dir = prefs.runtime_dir
        weights = Path(prefs.weights_path)
        if not weights.exists():
            self.report({"ERROR"}, "Weights missing - download them first")
            return {"CANCELLED"}
        # Fast-path a cached broken runtime; otherwise the worker probes it.
        if _runtime_probe_cache.get(runtime_dir) is False:
            self.report({"ERROR"}, "Runtime not usable - install or check it first")
            return {"CANCELLED"}

        def work(report, cancel_event):
            """Worker thread: NO bpy. Probe, MoGe-2 inference, publish depth.
            The inference child is terminated when cancel_event is set."""
            report(0.05, "Checking runtime…")
            if not runtime_ok(runtime_dir):
                raise RuntimeError("Runtime not usable - install or check it first")
            # Absolute, writable output folder (placement pref); mkdir so a
            # protected parent fails with a clear message instead of inside
            # the worker. Files carry the image-name prefix.
            out_dir = moge_scene.canonical_out_dir(image, prefs.depth_placement)
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
            except OSError as err:
                raise RuntimeError(f"Cannot create output folder {out_dir}: {err}")
            report(0.15, "Running MoGe-2 inference…")
            # The worker emits no parseable progress: ease toward the next
            # checkpoint so the bar keeps moving during inference.
            with runtime.creeping_progress(report, 0.15, 0.8,
                                           "Running MoGe-2 inference…"):
                out = moge_scene.run_worker(
                    runtime.runtime_python(Path(runtime_dir)), image, out_dir,
                    weights, device=prefs.device, cancel_event=cancel_event,
                    prefix=f"{image.stem}_")
            # camera_utils normalizes away depth/fov; the backdrop and the
            # report need them, so keep the raw worker output as well.
            paths = moge_scene.depth_outputs(image, out)
            raw = json.loads(paths["camera_params.json"].read_text(encoding="utf-8"))
            return {"image": image, "image_db": image_db, "raw": raw,
                    "depth_png": paths["depth.png"],
                    "params": paths["camera_params.json"], "out": out}

        def finish(payload):
            """Main thread (timer callback): ALL bpy work happens here."""
            t = time.perf_counter()
            scene = bpy.context.scene
            params = moge_scene.load_params(payload["params"])
            camera = moge_scene.correct_camera(scene, params)
            if plate:
                moge_scene.build_backdrop(scene, camera, payload["image"],
                                          payload["raw"], payload["image_db"])
            # Stage the depth map as the camera's second background image
            # (photo stays first).
            moge_scene.add_depth_background(
                camera, payload["image"], payload["image_db"], payload["depth_png"])
            raw = payload["raw"]
            total = time.perf_counter() - t_setup
            _trace("run_moge2 total {:.2f}s (apply {:.2f}s); worker: {}".format(
                total, time.perf_counter() - t,
                " ".join(f"{k}={v:.2f}s" for k, v in raw.get("timings", {}).items())))
            return (f"Camera {camera.name} corrected (fov_x {raw['fov_x_deg']} deg)"
                    + (f", backdrop plate at {raw['depth_m']['median']} m" if plate else "")
                    + f", {total:.1f}s total")

        if not tasks.start("run_moge2", work, finish):
            self.report({"ERROR"}, "Another SingleView task is running")
            return {"CANCELLED"}
        return {"FINISHED"}


class SINGLEVIEW_OT_set_resolution(bpy.types.Operator):
    bl_idname = "singleview.set_resolution"
    bl_label = "Match scene resolution to image"
    bl_description = "Set the scene render resolution to the image's dimensions"

    image_path: StringProperty(name="Image", subtype="FILE_PATH")

    @_safe_operator
    def execute(self, context):
        ref = _resolve_image_ref(context, self.image_path)
        if ref is None:
            self.report(
                {"ERROR"},
                "Pick an image file, open one in the Image Editor, or add a "
                "camera background image",
            )
            return {"CANCELLED"}
        try:
            width, height = moge_scene.image_dimensions(ref)
        except ValueError as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        scene = context.scene
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.resolution_percentage = 100
        self.report({"INFO"}, f"Scene resolution set to {width}x{height}")
        return {"FINISHED"}


class SINGLEVIEW_OT_fit_resolution(bpy.types.Operator):
    bl_idname = "singleview.fit_resolution"
    bl_label = "Fit resolution to image ratio"
    bl_description = ("Scale the scene render resolution to the image's aspect "
                      "ratio, keeping the scene's largest dimension - a "
                      "background image framed 'FIT' then fills the frame and "
                      "reconstruct matches the photo instead of cropping")

    image_path: StringProperty(name="Image", subtype="FILE_PATH")

    @_safe_operator
    def execute(self, context):
        ref = _resolve_image_ref(context, self.image_path)
        if ref is None:
            self.report(
                {"ERROR"},
                "Pick an image file, open one in the Image Editor, or add a "
                "camera background image",
            )
            return {"CANCELLED"}
        try:
            width, height = moge_scene.image_dimensions(ref)
        except ValueError as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        scene = context.scene
        sx, sy = scene.render.resolution_x, scene.render.resolution_y
        aspect = width / height
        if sx >= sy:
            new_x, new_y = sx, int(round(sx / aspect))
        else:
            new_x, new_y = int(round(sy * aspect)), sy
        scene.render.resolution_x = new_x
        scene.render.resolution_y = new_y
        self.report({"INFO"}, f"Scene resolution {sx}x{sy} -> {new_x}x{new_y} "
                              f"(image ratio {aspect:.3f})")
        return {"FINISHED"}


class SINGLEVIEW_OT_apply_camera_params(bpy.types.Operator):
    bl_idname = "singleview.apply_camera_params"
    bl_label = "Apply camera params"
    bl_description = "Apply a camera-params JSON (pipeline shape A or MoGe-2 shape B) to the scene camera"

    json_path: StringProperty(name="Camera params JSON", subtype="FILE_PATH")

    @_safe_operator
    def execute(self, context):
        # The panel field (scene property) feeds the button; json_path= still
        # wins for scripted calls. Empty: auto-derive the MoGe-2 run's own
        # output from the first background image, so the operator does what
        # its name says when called bare.
        ref = (self.json_path
               or getattr(context.scene, "singleview_json_path", "")).strip()
        derived = False
        if not ref:
            auto = moge_scene.default_params_json(context.scene)
            if auto is not None:
                ref, derived = str(auto), True
        if not ref:
            self.report({"ERROR"}, "Pick a camera-params JSON first (field "
                                   "above), or run MoGe-2 for the image")
            return {"CANCELLED"}
        try:
            params = moge_scene.load_params(Path(ref))
            camera = moge_scene.correct_camera(context.scene, params)
        except (FileNotFoundError, KeyError, ValueError, RuntimeError) as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        _trace(f"apply_camera_params: applied shape {params['shape']} "
               f"({Path(ref).name}{' auto-derived' if derived else ''}) "
               f"to {camera.name}")
        self.report({"INFO"}, f"Applied shape {params['shape']} params to {camera.name}")
        return {"FINISHED"}


class SINGLEVIEW_OT_reconstruct(bpy.types.Operator):
    bl_idname = "singleview.reconstruct"
    bl_label = "Reconstruct mesh from depth"
    bl_description = "Rebuild the scene mesh from a MoGe-2 depth output (reconstruct_from_depth.py)"

    moge_dir: StringProperty(name="MoGe output folder", subtype="DIR_PATH")
    use_photo: BoolProperty(
        name="Photo material",
        description="Show the reference photo on the mesh",
        default=True,
    )

    @_safe_operator
    def execute(self, context):
        t0 = time.perf_counter()
        ref = (self.moge_dir
               or getattr(context.scene, "singleview_moge_dir", "")).strip()
        moge_dir = Path(ref) if ref else moge_scene.default_moge_dir(context.scene)
        rfd = moge_scene.reconstruct_module()
        # Gate on the SAME pair resolution the reconstruction itself uses
        # (find_moge_pair: prefixed <stem>_depth.npy, legacy depth.npy, or
        # the folder's single *_depth.npy pair) - a prefixed-only run folder
        # (the 0.1.1 layout) is valid input.
        if moge_dir is None or rfd.find_moge_pair(moge_dir) is None:
            self.report(
                {"ERROR"},
                "Pick the MoGe-2 output folder (needs its depth + "
                "camera-params pair), or run MoGe-2 for the image first",
            )
            return {"CANCELLED"}
        image_name = None
        ref = (moge_scene.camera_background_image(context.scene)
               or moge_scene.active_image())
        if self.use_photo and ref is not None:
            image_name = ref.name
        # Prefixed output folders resolve their depth by the photo stem
        # (depth maps carry a _depth suffix).
        stem = None
        if ref is not None:
            fp = bpy.path.abspath(ref.filepath or ref.filepath_raw or "")
            if fp:
                stem = moge_scene.lookup_stem(fp)
        try:
            # Density dropdown (panel): 1/1, 1/2, 1/4 -> sampling stride.
            stride = max(1, int(getattr(context.scene,
                                        "singleview_recon_scale", "2")))
            # Edge check dropdown: stretch-ratio threshold or off.
            edge_check = getattr(context.scene, "singleview_edge_check", "20")
            edge_tol = None if edge_check == "off" else float(edge_check)
            obj = rfd.reconstruct(moge_dir, camera=context.scene.camera,
                                  stride=stride, image_name=image_name,
                                  edge_tol=edge_tol, stem=stem)
        except (ValueError, FileNotFoundError, OSError, RuntimeError) as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        _trace(f"reconstruct: {obj.name} from {moge_dir.name} "
               f"in {time.perf_counter() - t0:.2f}s")
        self.report({"INFO"}, f"Reconstructed {obj.name} from {moge_dir.name}")
        return {"FINISHED"}


class SINGLEVIEW_OT_cancel_task(bpy.types.Operator):
    bl_idname = "singleview.cancel_task"
    bl_label = "Cancel task"
    bl_description = "Cooperatively cancel the running background task"

    @_safe_operator
    def execute(self, context):
        if not tasks.busy():
            self.report({"INFO"}, "No task is running")
            return {"CANCELLED"}
        tasks.cancel()
        context.window_manager.singleview_task_status = "Cancelling…"
        return {"FINISHED"}