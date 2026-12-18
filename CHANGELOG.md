# Changelog

Notable changes per release, newest first. The release zip carries
runtime files only (see the README / release workflow); this file
documents every version for humans.

## [0.1.1] - 2026-12-18

Follow-up to the initial release, driven by one real-world photo
(exterior under an overcast sky) and preferences-panel feedback.

### Fixed

- **Non-finite depth (textureless sky) end to end.** Overcast sky can
  diverge to Inf/NaN in the model output (measured: 40.6% of pixels on
  a real photo). The depth visualization stretched over raw
  percentiles — with 40% Inf pixels, p98 = Inf collapsed the whole map
  to one flat color — and `camera_params.json` reported
  `max: Infinity` with a sky-inflated median. Now the visualization
  stretches over FINITE percentiles (non-finite pixels render as the
  far color), the JSON stats are finite-only with an additive
  `nonfinite_pixels` count, and reconstruction drops sky faces instead
  of unprojecting infinite vertices.
- **Garbage vertices at the scene origin.** The mesh emitted every grid
  vertex including Inf/NaN ones (only faces were masked), producing a
  fan of triangles converging to the origin; faces survived when only
  the top-left corner was kept. Non-finite points are now compacted out
  of the vertex list entirely, and a face survives only when all four
  corners are kept.
- **Flipped mesh normals.** Quads were wound clockwise as seen from the
  camera (image-row order in a camera space that looks down −Z), so
  every face normal pointed away from the photo. Winding is now
  counter-clockwise from the camera side; E2E asserts +Z normals on an
  identity camera.
- **CPU inference crash.** MoGe-2's fp16 autocast region is CUDA-only in
  practice: on CPU `conv2d` receives fp16 inputs against fp32 bias and
  raises `Input type (Half) and bias type (float) should be the same`
  after minutes of encoder work — CPU runs looked like they "died".
  The worker now passes `use_fp16=False` when the resolved device is
  CPU. The fp32 CPU path measures ~9 of 12 physical cores in use
  (the ~1-core readings were the fp16 path's single-threaded kernels);
  a full-resolution photo still takes minutes on CPU vs seconds on
  GPU, so GPU machines should stay on Auto (→CUDA).
- **Reconstruct rejected prefixed-only run folders.** The folder gate
  demanded the legacy unprefixed `depth.npy`, while the loader resolves
  `<stem>_depth.npy` pairs — every 0.1.1-layout run folder failed with
  "needs depth.npy + camera_params.json". The gate now uses the
  loader's own pair resolution (prefixed → legacy → glob).

### Added

- **Depth placement switch** (preference): run-folder (default, a
  `<stem>_moge2` subfolder) or next-to-image; in both modes the worker's
  three outputs carry the image-name prefix (`<stem>_camera_params.json`,
  `<stem>_depth.npy`, `<stem>_depth.png`) so folders stay self-identifying,
  and reconstruction/params lookup resolves prefixed pairs first with
  legacy unprefixed fallbacks (old scenes keep working). No more duplicate
  depth copies beside the photo.
- **Install everything button** (preferences): when **Check** finds
  neither the runtime venv nor the weights downloaded yet, one button
  provisions both in a single background task (runtime first, then
  weights; each step is skipped when already present, so it is safe to
  press on any machine). Check now records per-item verdicts that gate
  the button.
- **Edges dropdown** (Off / Light 10 / Normal 20 / Strict 40, default
  Normal): drops faces whose grid edges are over-stretched relative to
  the local depth scale — the long photo-textured streaks that bridge
  occlusions and far-field noise spikes. The check is a scale-free
  ratio (3D edge length vs `stride / f * |z|`); measured on the photo
  that triggered it: real geometry < 10, bridges/noise > 30, Normal
  drops 2.5% of faces. CLI parity: `--edge-tol`.

### Changed

- **License: GPL-3.0-or-later** (was MIT): the Blender extension
  platform requires GPL v3 or later for add-ons. LICENSE file added
  (ships inside the zip); the MoGe-2 weights stay under their own
  CC BY-NC-SA 4.0 (downloaded separately, never bundled).
- **Platform data dir**: runtime venv, weights and log defaulted to
  `%APPDATA%\singleview` on every platform (which silently became
  `~/singleview` on POSIX); they now use the platform data dir —
  `%APPDATA%\singleview` (Windows), `~/Library/Application Support/
  singleview` (macOS), `$XDG_DATA_HOME/singleview` or
  `~/.local/share/singleview` (Linux). Pref defaults follow
  automatically; Windows installs are unaffected. The weights-download
  curl fallback (for machines where Python sockets are blocked) now uses
  `curl` on POSIX instead of the Windows-only `curl.exe`. Pre-release
  change - no migration needed.
- **Preferences buttons**: one row on a wide window (>= 520 px), a
  column on a narrow one; **Install runtime** and **Download weights**
  stay inert until **Check** ran this session (draw-time gate; scripted
  calls unaffected).

## [0.1.0] - 2026-12-17

Initial release: MoGe-2 metric depth + intrinsics from a photo, camera
matching (apply params JSON), staged depth publish, reconstruction mesh
with projective photo material and region cuts, background tasks with
cooperative cancel, device choice (Auto / CUDA / CPU) with runtime
provisioning, weights naming + migration. See the README for the
operator table.