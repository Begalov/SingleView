"""Panel drawing: the background-task status box + the whole add-on UI
appended into Blender's own Background Images panel."""

from . import moge_scene
from .operators import (SINGLEVIEW_OT_apply_camera_params,
                        SINGLEVIEW_OT_cancel_task,
                        SINGLEVIEW_OT_fit_resolution,
                        SINGLEVIEW_OT_reconstruct,
                        SINGLEVIEW_OT_run_moge2,
                        SINGLEVIEW_OT_set_resolution,
                        _image_available)


def _draw_task_status(layout, context):
    """Status + progress + cancel button while a background task runs."""
    wm = context.window_manager
    if not wm.singleview_task_running:
        return
    box = layout.box()
    box.label(text=wm.singleview_task_status or "Working…")
    # NB: UILayout.progress does not exist (measured 5.3). A slider prop is
    # user-draggable (owner: "the value is editable"), so show a read-only
    # percentage label instead - the pump updates it while a task runs.
    box.label(text=f"Progress: {wm.singleview_task_progress * 100:.0f}%")
    box.operator(SINGLEVIEW_OT_cancel_task.bl_idname, icon="CANCEL")


def _draw_camera_background(self, context):
    """The whole add-on UI, drawn inside Blender's own 'Background Images'
    panel (Properties > Camera data tab) - one home instead of separate
    panels. Appended to DATA_PT_camera_background_image at register()."""
    layout = self.layout
    _draw_task_status(layout, context)
    scene = context.scene
    # Gray out buttons whose input is missing: the image-driven ones mirror
    # the operators' fallback chain (active camera's first enabled background
    # image, then an Image Editor image). Draw-time gating only - scripted
    # explicit-path calls still work (poll cannot see operator arguments).
    image_ok = _image_available(context)
    json_ok = (bool(scene.singleview_json_path)
               or moge_scene.default_params_json(scene) is not None)
    moge_ok = (bool(scene.singleview_moge_dir)
               or moge_scene.default_moge_dir(scene) is not None)
    layout.prop(scene, "singleview_add_plate", text="Plate")
    row = layout.row()
    row.enabled = image_ok
    row.operator(SINGLEVIEW_OT_run_moge2.bl_idname, icon="IMAGE")
    res_row = layout.row(align=True)
    res_row.enabled = image_ok
    res_row.operator(SINGLEVIEW_OT_set_resolution.bl_idname, text="Size",
                     icon="RENDER_SWAP_DIMENSIONS")
    res_row.operator(SINGLEVIEW_OT_fit_resolution.bl_idname, text="Ratio",
                     icon="ZOOM_ALL")
    layout.prop(scene, "singleview_json_path", text="JSON")
    json_row = layout.row()
    json_row.enabled = json_ok
    json_row.operator(SINGLEVIEW_OT_apply_camera_params.bl_idname,
                      icon="ORIENTATION_GIMBAL")
    layout.prop(scene, "singleview_moge_dir", text="MoGe dir")
    density_row = layout.row(align=True)
    density_row.prop(scene, "singleview_recon_scale", text="Density")
    density_row.prop(scene, "singleview_edge_check", text="Edges")
    recon_row = layout.row()
    recon_row.enabled = moge_ok
    recon_row.operator(SINGLEVIEW_OT_reconstruct.bl_idname,
                       icon="OUTLINER_DATA_MESH")