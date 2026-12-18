"""Bridge between the Blender side and the MoGe-2 runtime subprocess.

Keeps the bpy work (worker invocation, camera correction, backdrop plate)
separate from the extension's UI operators. The camera applier
(camera_utils.py) and the depth->mesh reconstruction (reconstruct_from_depth.py)
live in this package, so the extension is self-contained: it needs nothing
outside its own folder.
"""

import tempfile
from pathlib import Path

import bpy

from . import camera_utils
from . import runtime

_WORKER = Path(__file__).resolve().parent / "moge_worker.py"
UNPACK_DIR = Path(tempfile.gettempdir()) / "singleview_unpack"


def camera_background_image(scene):
    """First *enabled* image of the scene camera's background images, or None.

    Camera data carries a `background_images` collection (Blender 4.3+);
    the add-on acts on the first entry that is both filled and enabled
    (show_background_image) - disabled entries are skipped.
    """
    camera = scene.camera
    if camera is None or camera.data is None:
        return None
    for item in camera.data.background_images:
        if item.image is not None and item.show_background_image:
            return item.image
    return None


def image_dimensions(image_ref):
    """(width, height) of an image given as file path or datablock name."""
    candidate = Path(image_ref).expanduser()
    if candidate.is_file():
        datablock = bpy.data.images.load(str(candidate), check_existing=True)
    else:
        datablock = bpy.data.images.get(image_ref)
    if datablock is None:
        raise ValueError(
            f"No image file or datablock named {image_ref!r} to measure")
    width, height = datablock.size
    if width < 1 or height < 1:
        raise ValueError(f"Image {datablock.name!r} reports no dimensions")
    return int(width), int(height)


def active_image():
    """The image shown in an Image Editor, or None.

    The current window's editors first (the operator's context window), then
    any other window's. NB: context has no image_user attribute (and the
    operator may be invoked from any editor), so the areas are scanned
    directly.
    """
    current = bpy.context.window
    windows = ([current] if current is not None else []) + [
        w for w in bpy.context.window_manager.windows if w is not current]
    for window in windows:
        for area in window.screen.areas:
            if area.type == "IMAGE_EDITOR" and area.spaces.active.image:
                return area.spaces.active.image
    return None


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _clean_stem(name: str) -> str:
    """Datablock name with trailing non-image suffixes stripped."""
    stem, suffix = name, Path(name).suffix.lower()
    while suffix and suffix not in _IMAGE_EXTS:
        stem = stem[: -len(suffix)]
        suffix = Path(stem).suffix.lower()
    return stem


def _unpack_name(datablock) -> str:
    """File name for packed bytes: always ends in a real image extension.

    Datablock names keep the source extension, but source files can carry
    junk suffixes (downloader renames, e.g. ".fspy"); cv2 picks its decoder
    by extension, so the name is normalized before writing.
    """
    stem = _clean_stem(datablock.name)
    suffix = Path(stem).suffix.lower()
    if not suffix:
        alt = Path(datablock.filepath_raw or datablock.filepath).suffix.lower()
        suffix = alt if alt in _IMAGE_EXTS else ".png"
        stem += suffix
    return stem


def unpack_image(image_ref):
    """Resolve `image_ref` to a file the MoGe-2 worker can read.

    Accepts a file path or an image datablock name. Packed datablocks have no
    file on disk, so their packed bytes are unpacked to a temp file first.

    Returns:
        (path, datablock_or_None): the readable file path, plus the datablock
        to reuse for the backdrop texture when the reference named one.

    Raises:
        ValueError: nothing readable matches the reference.
    """
    candidate = Path(image_ref).expanduser()
    if candidate.is_file():
        return candidate.resolve(), None

    datablock = bpy.data.images.get(image_ref) or next(
        (img for img in bpy.data.images if img.name == candidate.stem), None)
    if datablock is None:
        raise ValueError(
            f"No image file or datablock named {image_ref!r} "
            "(pack the image into the .blend and pass its datablock name)")

    if datablock.packed_file is not None:
        UNPACK_DIR.mkdir(parents=True, exist_ok=True)
        unpacked = UNPACK_DIR / _unpack_name(datablock)
        unpacked.write_bytes(datablock.packed_file.data)
        return unpacked, datablock

    # Expand Blender-relative ('//') paths before judging them missing.
    filepath = bpy.path.abspath(datablock.filepath or datablock.filepath_raw or "")
    if filepath and Path(filepath).is_file():
        return Path(filepath).resolve(), datablock

    # The recorded source file may carry a junk suffix the real file lacks.
    alt = Path(filepath).with_name(_clean_stem(datablock.name)) if filepath else None
    if alt is not None and alt.is_file():
        return alt.resolve(), datablock

    # Pixels still in memory (source file vanished): rescue them. NB:
    # Image.save() fails here ("does not have any image data" - the
    # file-backed buffer fails the save-path check even though has_data is
    # True), and Python-side pixel copies (pixels/foreach_set) come out
    # corrupted; save_render reads the C-level buffer and is faithful
    # (verified: mean within ~4%, structure intact).
    if datablock.has_data:
        UNPACK_DIR.mkdir(parents=True, exist_ok=True)
        unpacked = UNPACK_DIR / f"{_clean_stem(datablock.name)}.png"
        datablock.save_render(filepath=str(unpacked))
        return unpacked.resolve(), datablock

    raise ValueError(
        f"Image datablock {datablock.name!r} is neither packed nor on disk "
        f"(filepath: {datablock.filepath!r}); pack it (Image > Pack) or fix its filepath")


def canonical_out_dir(image, placement):
    """Where the worker's outputs live for a depth placement preference.

    "run_folder" (default): a <stem>_moge2 subfolder next to the image;
    "next_to_image": the image's own folder (no subfolder). Either way the
    files carry the image-name prefix (see depth_outputs).
    """
    image = Path(image)
    if placement == "next_to_image":
        return image.parent
    return image.parent / f"{image.stem}_moge2"


def depth_outputs(image, out_dir):
    """Prefixed worker output paths for `image` inside `out_dir`."""
    out_dir = Path(out_dir)
    stem = Path(image).stem
    return {"depth.png": out_dir / f"{stem}_depth.png",
            "depth.npy": out_dir / f"{stem}_depth.npy",
            "camera_params.json": out_dir / f"{stem}_camera_params.json"}


def lookup_stem(path):
    """Photo stem for prefixed lookups; depth maps carry a _depth suffix."""
    stem = Path(path).stem
    return stem[: -len("_depth")] if stem.endswith("_depth") else stem


def _pair_in(directory, stem=None):
    """(npy, json) present in `directory`: the stem-prefixed pair first
    (current layout), then the legacy unprefixed names. None when absent."""
    candidates = []
    if stem:
        candidates.append((directory / f"{stem}_depth.npy",
                           directory / f"{stem}_camera_params.json"))
    candidates.append((directory / "depth.npy", directory / "camera_params.json"))
    for npy, params in candidates:
        if npy.is_file() and params.is_file():
            return npy, params
    return None


def add_depth_background(camera, image_path, image_db=None, depth_path=None):
    """Stage the source photo and the depth map as camera background images.

    The photo stays the first entry (added when the camera has no background
    images yet); the depth map becomes the second (Blender 4.3+
    Camera.data.background_images). Re-runs reuse existing datablocks and
    items instead of duplicating them.
    """
    collection = camera.data.background_images

    photo_db = image_db
    if photo_db is None:
        # Plain file reference: only stage the photo when the camera has no
        # background images at all (the owner's flow already has it first).
        if not any(item.image is not None for item in collection):
            photo_db = bpy.data.images.load(str(image_path), check_existing=True)
    if photo_db is not None and not any(item.image is photo_db for item in collection):
        collection.new().image = photo_db

    if depth_path is None:
        return None
    depth_db = bpy.data.images.load(str(depth_path), check_existing=True)
    if not any(item.image is depth_db for item in collection):
        item = collection.new()
        item.image = depth_db
        # Start hidden (show checkbox off): the depth PNG is opaque and
        # would cover the photo; toggle it on when you want to inspect it.
        item.show_background_image = False
    return depth_db


def reconstruct_module():
    """The vendored reconstruct_from_depth module (imports numpy - lazy)."""
    from . import reconstruct_from_depth
    return reconstruct_from_depth


def _run_dirs_for(image_db):
    """Candidate output dirs for an image datablock with the lookup stem,
    in order: the image's own folder (both new layouts keep the artifacts
    beside or inside what the image points at), its <stem>_moge2 folder
    (legacy photo-side runs), and - for a depth map - the photo's run
    folder. Empty when the source file is missing (packed images)."""
    filepath = bpy.path.abspath(image_db.filepath or image_db.filepath_raw or "")
    if not filepath or not Path(filepath).is_file():
        return []
    path = Path(filepath)
    stem = lookup_stem(path)
    dirs = [(path.parent, stem)]
    dirs.append((path.parent / f"{path.stem}_moge2", stem))
    if path.stem.endswith("_depth"):
        dirs.append((path.parent / f"{path.stem[: -len('_depth')]}_moge2", stem))
    return dirs


def _bg_and_editor_images(scene):
    """The scene camera's enabled background images (in order), then the
    Image Editor image (when any) - the fallback chain the operators use."""
    images = []
    camera = scene.camera
    if camera is not None and camera.data is not None:
        images.extend(item.image for item in camera.data.background_images
                      if item.image is not None and item.show_background_image)
    editor = active_image()
    if editor is not None:
        images.append(editor)
    return images


def default_moge_dir(scene):
    """The output folder (holding a depth.npy + camera_params.json pair)
    derivable from the camera's background images - enabled ones in order,
    then the Image Editor image. Both placement layouts resolve (prefixed
    names) plus the legacy unprefixed run folders, so old scenes keep
    working. None when nothing readable derives an existing pair."""
    for image in _bg_and_editor_images(scene):
        for candidate, stem in _run_dirs_for(image):
            if _pair_in(candidate, stem) is not None:
                return candidate
    return None


def default_params_json(scene):
    """camera_params.json of the first derivable output folder (same chain
    as default_moge_dir), or None."""
    for image in _bg_and_editor_images(scene):
        for candidate, stem in _run_dirs_for(image):
            pair = _pair_in(candidate, stem)
            if pair is not None:
                return pair[1]
    return None


def run_worker(python, image, out_dir, checkpoint, device="auto", timeout=900,
               cancel_event=None, prefix=""):
    """Run the MoGe-2 worker in the runtime venv. Returns the output folder.

    `device` is passed through to the worker: "auto" resolves there via
    torch.cuda.is_available() (the resolved device lands in the JSON),
    "cuda"/"cpu" force it (explicit cuda fails when unavailable).
    `prefix` prefixes the worker's output file names (image-name prefix).

    With cancel_event the child process is terminated when the event is set
    (runtime.Cancelled) - cooperative cancel for the background-task manager.
    """
    out_dir = Path(out_dir)
    cmd = [str(python), str(_WORKER), "--image", str(image),
           "--out-dir", str(out_dir), "--checkpoint", str(checkpoint),
           "--device", device]
    if prefix:
        cmd += ["--prefix", prefix]
    returncode, out, err = runtime.run_capture(cmd, timeout, cancel_event=cancel_event)
    if returncode != 0:
        tail = (err or out).strip().splitlines()
        raise RuntimeError(
            f"MoGe-2 worker failed (out_dir={out_dir}): "
            + (tail[-1] if tail else "no output"))
    return out_dir


def ensure_camera(scene, name="MoGeCamera"):
    """Return the scene camera, creating a neutral one at the origin if none."""
    cam = camera_utils.find_camera(scene)
    if cam is not None:
        return cam
    cam_data = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def correct_camera(scene, params, name=None):
    """Apply parsed camera params (shape A or B) to the scene camera."""
    cam = ensure_camera(scene)
    camera_utils.apply_camera_params(cam, params, scene)
    if scene.camera is None:
        scene.camera = cam
    return cam


def _half_extents(params, depth):
    """Half width/height (meters) of the camera frustum at `depth` meters."""
    width, height = params["resolution"]
    fx = params["intrinsics_px"]["fx"]
    fy = params["intrinsics_px"]["fy"]
    return depth * 0.5 * width / fx, depth * 0.5 * height / fy


def build_backdrop(scene, camera, image_path, params, image_db=None):
    """Add an emission plane with `image_path` filling the frustum at median depth.

    `image_db` (optional) reuses an existing image datablock - e.g. a packed
    one - instead of loading the file again.

    The plane is parented to the camera at local -Z, so it acts as a
    camera-locked background plate: objects nearer than the plate occlude it,
    and its size matches what the photo should cover at that metric distance.
    """
    depth = float(params["depth_m"]["median"])
    half_w, half_h = _half_extents(params, depth)

    image = image_db if image_db is not None else bpy.data.images.load(str(image_path))
    image.name = image.name or Path(image_path).stem

    material = bpy.data.materials.new(f"{image.name}_backdrop")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(texture.outputs["Color"], emission.inputs["Color"])
    material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])

    mesh = bpy.data.meshes.new(f"{image.name}_backdrop")
    mesh.from_pydata([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)],
                     [], [(0, 1, 2, 3)])
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for loop, uv in zip(mesh.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv_layer.data[loop.index].uv = uv

    plane = bpy.data.objects.new(f"Backdrop_{image.name}", mesh)
    scene.collection.objects.link(plane)
    plane.data.materials.append(material)
    plane.parent = camera
    plane.location = (0.0, 0.0, -depth)
    plane.scale = (2 * half_w, 2 * half_h, 1.0)
    return plane


def load_params(json_path):
    """Parse a camera-params JSON with the shape-aware loader."""
    return camera_utils.load_camera_params(json_path)