"""SingleView Blender extension.

Provisions the MoGe-2 runtime (reuse an existing venv or download one), sets
up a scene from a camera background image and matches the Blender camera to
the photo via MoGe-2 metric geometry.

Modern Blender extension (blender_manifest.toml, no bl_info). Heavy inference
never runs in Blender's interpreter: runtime.py provisions a venv and the
moge_worker.py script runs in it as a subprocess.

Module map: state.py (shared runtime state) / operators.py (all operators) /
prefs.py (preferences UI) / ui.py (panel drawing) / tasks.py (background-task
plumbing) / runtime.py (venv + weights provisioning) / moge_scene.py (bpy
bridge) / camera_utils.py + reconstruct_from_depth.py (camera applier +
depth->mesh reconstruction).
"""

import time

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty

from . import tasks
from .operators import (SINGLEVIEW_OT_apply_camera_params,
                        SINGLEVIEW_OT_cancel_task,
                        SINGLEVIEW_OT_check,
                        SINGLEVIEW_OT_download_weights,
                        SINGLEVIEW_OT_fit_resolution,
                        SINGLEVIEW_OT_install_runtime,
                        SINGLEVIEW_OT_reconstruct,
                        SINGLEVIEW_OT_run_moge2,
                        SINGLEVIEW_OT_set_resolution,
                        SINGLEVIEW_OT_setup_all)
from .prefs import SINGLEVIEW_AddonPreferences
from .tasks import trace as _trace
from .ui import _draw_camera_background

_IMPORT_T0 = time.perf_counter()

classes = (
    SINGLEVIEW_AddonPreferences,
    SINGLEVIEW_OT_check,
    SINGLEVIEW_OT_install_runtime,
    SINGLEVIEW_OT_download_weights,
    SINGLEVIEW_OT_setup_all,
    SINGLEVIEW_OT_run_moge2,
    SINGLEVIEW_OT_set_resolution,
    SINGLEVIEW_OT_fit_resolution,
    SINGLEVIEW_OT_apply_camera_params,
    SINGLEVIEW_OT_reconstruct,
    SINGLEVIEW_OT_cancel_task,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    if not hasattr(bpy.types.Scene, "singleview_json_path"):
        bpy.types.Scene.singleview_json_path = StringProperty(
            name="Camera params JSON",
            description="JSON for 'Apply camera params' (shape A or shape B)",
            subtype="FILE_PATH",
        )
    if not hasattr(bpy.types.Scene, "singleview_add_plate"):
        bpy.types.Scene.singleview_add_plate = BoolProperty(
            name="Backdrop plate",
            description="Add an emission backdrop plate at the predicted depth",
            default=False,
        )
    if not hasattr(bpy.types.Scene, "singleview_recon_scale"):
        bpy.types.Scene.singleview_recon_scale = EnumProperty(
            name="Mesh density",
            description="Vertex grid density for 'Reconstruct mesh from depth'",
            items=[("1", "1/1", "Original resolution (stride 1)"),
                   ("2", "1/2", "Half resolution (stride 2)"),
                   ("4", "1/4", "Quarter resolution (stride 4)")],
            default="2",
        )
    if not hasattr(bpy.types.Scene, "singleview_edge_check"):
        bpy.types.Scene.singleview_edge_check = EnumProperty(
            name="Edge check",
            description=("Drop faces whose grid edges are over-stretched "
                         "vs the local depth scale (occlusion bridges and "
                         "far-field noise spikes)"),
            items=[("off", "Off", "Keep every finite face"),
                   ("10", "Light", "Stretch ratio 10"),
                   ("20", "Normal", "Stretch ratio 20"),
                   ("40", "Strict", "Stretch ratio 40")],
            default="20",
        )
    if not hasattr(bpy.types.Scene, "singleview_moge_dir"):
        bpy.types.Scene.singleview_moge_dir = StringProperty(
            name="MoGe output folder",
            description="Folder with depth.npy + camera_params.json for "
                        "'Reconstruct mesh from depth' (empty: derive from "
                        "the first background image)",
            subtype="DIR_PATH",
        )
    # Background-task status, drawn by _draw_task_status in both panels;
    # written by tasks.start/pump on the main thread only.
    if not hasattr(bpy.types.WindowManager, "singleview_task_running"):
        bpy.types.WindowManager.singleview_task_running = BoolProperty(
            name="Task running",
            description="A SingleView background task is running",
        )
    if not hasattr(bpy.types.WindowManager, "singleview_task_status"):
        bpy.types.WindowManager.singleview_task_status = StringProperty(
            name="Task status",
            description="Current status line of the background task",
        )
    if not hasattr(bpy.types.WindowManager, "singleview_task_progress"):
        bpy.types.WindowManager.singleview_task_progress = FloatProperty(
            name="Task progress",
            description="0..1 progress of the background task",
            subtype="FACTOR", default=0.0, min=0.0, max=1.0,
        )
    # One home for the UI: append into Blender's own Background Images panel
    # (camera data tab) instead of shipping separate panels.
    if hasattr(bpy.types, "DATA_PT_camera_background_image"):
        bpy.types.DATA_PT_camera_background_image.append(_draw_camera_background)
    else:
        _trace("WARNING: DATA_PT_camera_background_image not found - no panel UI")
    _trace(f"enabled: import+register took {(time.perf_counter() - _IMPORT_T0) * 1000:.0f} ms")


def unregister():
    # Stop the timer BEFORE removing the WindowManager properties it writes.
    tasks.abort()
    if hasattr(bpy.types.WindowManager, "singleview_task_running"):
        del bpy.types.WindowManager.singleview_task_running
    if hasattr(bpy.types.WindowManager, "singleview_task_status"):
        del bpy.types.WindowManager.singleview_task_status
    if hasattr(bpy.types.WindowManager, "singleview_task_progress"):
        del bpy.types.WindowManager.singleview_task_progress
    if hasattr(bpy.types, "DATA_PT_camera_background_image"):
        bpy.types.DATA_PT_camera_background_image.remove(_draw_camera_background)
    if hasattr(bpy.types.Scene, "singleview_json_path"):
        del bpy.types.Scene.singleview_json_path
    if hasattr(bpy.types.Scene, "singleview_add_plate"):
        del bpy.types.Scene.singleview_add_plate
    if hasattr(bpy.types.Scene, "singleview_recon_scale"):
        del bpy.types.Scene.singleview_recon_scale
    if hasattr(bpy.types.Scene, "singleview_edge_check"):
        del bpy.types.Scene.singleview_edge_check
    if hasattr(bpy.types.Scene, "singleview_moge_dir"):
        del bpy.types.Scene.singleview_moge_dir
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)