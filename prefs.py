"""Extension preferences: runtime venv + weights paths (persisted in userprefs)."""

import bpy
from bpy.props import EnumProperty, StringProperty

from . import runtime
from .operators import (SINGLEVIEW_OT_check,
                        SINGLEVIEW_OT_download_weights,
                        SINGLEVIEW_OT_install_runtime,
                        SINGLEVIEW_OT_setup_all)
from .state import _status
from .ui import _draw_task_status


class SINGLEVIEW_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    runtime_dir: StringProperty(
        name="Runtime venv",
        description="Python venv holding torch + the moge package",
        subtype="DIR_PATH",
        default=str(runtime.appdata_dir() / "runtime"),
    )
    weights_path: StringProperty(
        name="MoGe-2 weights",
        description="Path to the MoGe-2 weights file (moge-2-vitl.pt)",
        subtype="FILE_PATH",
        default=str(runtime.appdata_dir() / "weights" / runtime.WEIGHTS_FILENAME),
    )
    device: EnumProperty(
        name="Device",
        description=("Inference device for MoGe-2; also picks the torch build "
                     "the runtime installer provisions"),
        items=[("auto", "Auto", "CUDA when available, else CPU"),
               ("cuda", "CUDA", "Require the GPU (fail when unavailable)"),
               ("cpu", "CPU", "Force CPU inference + CPU torch wheels")],
        default="auto",
    )
    depth_placement: EnumProperty(
        name="Depth placement",
        description=("Where the MoGe-2 outputs (params JSON + depth npy/png) "
                     "are written; files always carry the image-name prefix"),
        items=[("run_folder", "Run folder",
                "All outputs in a <stem>_moge2 subfolder next to the photo"),
               ("next_to_image", "Next to image",
                "All outputs beside the photo; no subfolder")],
        default="run_folder",
    )

    def draw(self, context):
        layout = self.layout
        _draw_task_status(layout, context)
        layout.label(text=f"Runtime: {_status['runtime']}")
        layout.label(text=f"Weights: {_status['weights']}")
        # Install/download act on the machine: keep them inert until Check
        # ran this session (draw-time gate; scripted calls are unaffected).
        # NB: layout.operator() takes no enabled kwarg in 5.3 - the gate
        # lives on a sub-row (.enabled) around each button.
        ready = _status["checked"]
        # Responsive: three buttons fit one row when the window is wide
        # enough, otherwise stack them as a column.
        region = getattr(context, "region", None)
        wide = region is not None and region.width >= 520
        row = layout.row(align=True) if wide else layout
        row.operator(SINGLEVIEW_OT_check.bl_idname,
                     text="Check", icon="VIEWZOOM")
        for op, text, icon in (
                (SINGLEVIEW_OT_install_runtime, "Install runtime", "FILE"),
                (SINGLEVIEW_OT_download_weights, None, "IMPORT")):
            sub = row.row(align=True)
            sub.enabled = ready
            sub.operator(op.bl_idname, text=text, icon=icon)
        # Fresh machine: Check found neither the runtime nor the weights -
        # one button provisions both in a single task. Check's per-item
        # verdicts gate it (draw-time like the buttons above; the operator
        # skips each step that is already present anyway).
        if ready and not _status["runtime_ok"] and not _status["weights_ok"]:
            layout.operator(SINGLEVIEW_OT_setup_all.bl_idname,
                            text="Install everything (runtime + weights)",
                            icon="PACKAGE")
        layout.prop(self, "runtime_dir", text="Runtime venv")
        layout.prop(self, "weights_path", text="Weights")
        layout.prop(self, "device", text="Device")
        # Prefs live in userprefs; make the save explicit so changes survive
        # restarts even when Blender's save-on-exit is off.
        layout.operator("wm.save_userpref", text="Save Preferences", icon="FILE_TICK")