"""Extension preferences: runtime venv + weights paths (persisted in userprefs)."""

import bpy
from bpy.props import EnumProperty, StringProperty

from . import runtime
from .operators import (SINGLEVIEW_OT_check,
                        SINGLEVIEW_OT_download_weights,
                        SINGLEVIEW_OT_install_runtime)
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

    def draw(self, context):
        layout = self.layout
        _draw_task_status(layout, context)
        layout.label(text=f"Runtime: {_status['runtime']}")
        layout.label(text=f"Weights: {_status['weights']}")
        row = layout.row(align=True)
        row.operator(SINGLEVIEW_OT_check.bl_idname, text="Check", icon="VIEWZOOM")
        row.operator(SINGLEVIEW_OT_install_runtime.bl_idname,
                     text="Install runtime", icon="FILE")
        layout.operator(SINGLEVIEW_OT_download_weights.bl_idname, icon="IMPORT")
        layout.prop(self, "runtime_dir", text="Runtime venv")
        layout.prop(self, "weights_path", text="Weights")
        layout.prop(self, "device", text="Device")
        # Prefs live in userprefs; make the save explicit so changes survive
        # restarts even when Blender's save-on-exit is off.
        layout.operator("wm.save_userpref", text="Save Preferences", icon="FILE_TICK")