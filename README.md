# SingleView Blender extension

Match Blender camera to photo with Microsoft MoGe-2 ViT-L: estimate camera
intrinsics + metric depth from a single photo, apply it to the scene camera, and rebuild the scene mesh from the depth map.

## Install

Preferences > Get Extensions > ▾ > *Install from Disk…* (a
`SingleView_v<version>.zip` build), then enable SingleView.

## Workflow

1. **Preferences:** *Install runtime* (creates a venv with torch + MoGe) +
   *Download weights* — or point the prefs at an existing venv + weights
   file. On a fresh machine, after **Check** reports both missing, a single
   **Install everything (runtime + weights)** button appears and provisions
   both in one task. **Device** (Auto/CUDA/CPU) picks the inference device
   and the torch build (CPU-only machines skip the ~2.5 GB CUDA wheels).
2. Load the photo as a camera background image (or open it in the Image
   Editor) and press **Run MoGe-2**. Outputs (prefixed with the image
   name: `<stem>_camera_params.json`, `<stem>_depth.npy`,
   `<stem>_depth.png`) land per the **Depth placement** preference - a
   `<stem>_moge2` subfolder (default) or beside the photo - and the depth
   map is staged as a hidden second background image; an optional backdrop
   plate lands at the predicted metric depth.
3. **Size**/**Ratio** align the render resolution with the photo; **Apply
   camera params** matches the camera (called with nothing, it auto-finds
   the run's `camera_params.json`).
4. **Reconstruct mesh from depth** builds the geometry (camera-locked,
   idempotent, optional photo material) — from the photo's run folder or
   straight from the staged depth map.

Long operations run as cancellable background tasks with live progress;
activity is traced to `singleview.log` in the extension's data directory
(`%APPDATA%\singleview` on Windows, `~/.local/share/singleview` on
Linux, `~/Library/Application Support/singleview` on macOS).

## Operators

| idname | Does |
|---|---|
| `singleview.check` | Probe the runtime venv + weights file |
| `singleview.install_runtime` | Create the venv (uv, else pip) |
| `singleview.download_weights` | Fetch `moge-2-vitl.pt`; the folder gets a README with the model card + license |
| `singleview.setup_all` | Runtime + weights in one task (fresh-machine setup; shown by the prefs after Check when both are missing, each step skipped when present) |
| `singleview.run_moge2` | Intrinsics + metric depth from the image; publish + stage depth |
| `singleview.set_resolution` / `fit_resolution` | Match render resolution to the image (size / aspect ratio) |
| `singleview.apply_camera_params` | Apply a params JSON (shape A: full pose; shape B: MoGe intrinsics); bare = auto-derive |
| `singleview.reconstruct` | Mesh from a `<stem>_moge2` run folder; Density dropdown 1/1, 1/2, 1/4 sets the vertex grid, Edges dropdown (Off/10/20/40) drops over-stretched faces (occlusion bridges, far-field noise) |
| `singleview.cancel_task` | Cancel the running background task |

## Notes

- Inference runs in a **separate subprocess venv**, never Blender's
  interpreter (Blender's bundled Python cannot import torch built for a
  different version). Hand-made venvs: `requirements.txt` lists the
  packages — then point Preferences at them.
- The extension code is **GPL-3.0-or-later** (LICENSE) — required by
  Blender's official extension platform for add-ons. Nothing
  third-party is bundled: MoGe (MIT source) and the weights are
  downloaded at runtime under their own licenses.
- The model weights are **CC BY-NC-SA 4.0** (non-commercial) — the MoGe
  source's MIT license does not cover them; the weights folder README
  links the [model card](https://huggingface.co/microsoft/moge-2-vitl).
- Packed images are unpacked automatically; junk-suffixed source files are
  normalized before cv2 decoding.

## Commands

```sh
blender --command extension validate      :: manifest check (run in the ext folder)
blender --command extension build         :: zip package
```

## Tests

The tests (`tests/`) are not part of the release zip; they live on the
development branch and run locally (there is no Blender on the CI
runners). The release zip is built by GitHub Actions from `git archive`
on `v*` tags (`.gitattributes` export-ignore mirrors the manifest's
exclude pattern):

```sh
blender --background --python-exit-code 1 --python tests\test_extension_e2e.py
blender --background --python-exit-code 1 --python tests\test_camera_utils.py
```

The E2E needs a runtime venv + the MoGe-2 weights + a sample image —
override with `SINGLEVIEW_TEST_VENV` / `SINGLEVIEW_TEST_WEIGHTS` /
`SINGLEVIEW_TEST_IMAGE` (camera_utils' sample: `SINGLEVIEW_TEST_SAMPLE_B`).
Missing assets SKIP cleanly, never fail; the E2E's asserts are tied to the
default sample image's known values.

## Credits

Built with a local AI stack:
[Strata](https://github.com/Niko1221/Strata) ·
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
(base: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)) ·
[opencode](https://opencode.ai/)

Runtime & code:
[Microsoft MoGe](https://github.com/microsoft/MoGe) (MIT; weights:
[microsoft/moge-2-vitl](https://huggingface.co/microsoft/moge-2-vitl),
CC BY-NC-SA 4.0) ·
[utils3d-moge](https://github.com/EasternJournalist/utils3d-moge) ·
[PyTorch](https://pytorch.org/) · [OpenCV](https://opencv.org/) ·
[NumPy](https://numpy.org/) · [uv](https://github.com/astral-sh/uv) ·
[Blender](https://www.blender.org/)
