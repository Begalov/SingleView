r"""Reconstruct a scene mesh from a MoGe-2 raw depth map.

Companion to ``camera_utils.py``: that module puts the *camera* from a
single-view estimate into Blender; this module puts the *geometry* in.

The MoGe-2 worker (``moge_worker.py``, same folder) writes,
per image folder:

* ``camera_params.json`` - shape B intrinsics + depth statistics
* ``depth.png``          - lossy turbo-colormap visualization (review only)
* ``depth.npy``          - raw float32 metric depth, shape (H, W)

``depth.npy`` is the reconstruction source: each pixel unprojects to a
3D point with the shape-B intrinsics. MoGe points use the OpenCV camera
convention (x right, y down, z forward); Blender cameras look down -Z with
y up, so y and z are flipped below.

Usage inside Blender (the extension's Reconstruct button does exactly
this; MCP, text editor and headless work the same way)::

    import sys
    sys.path.insert(0, r"<path>\extension\singleview")
    import reconstruct_from_depth as rfd

    obj = rfd.reconstruct(r"...\\image_moge2")                 # mesh + photo material
    anchors = rfd.make_anchors(r"...\\image_moge2", step_px=64)  # uv + xyz points

Headless::

    blender file.blend --background --python reconstruct_from_depth.py -- ^
        --moge-dir DIR [--camera NAME] [--stride 2] [--edge-tol 20]
        [--anchors PATH]
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

COLLECTION_NAME = "MoGeRecon"


def find_moge_pair(moge_dir, stem=None):
    """(depth.npy, camera_params.json) paths present in `moge_dir`, or None.

    One resolution order for every consumer (the reconstruct operator's
    gate, load_moge_output, the CLI): the stem-prefixed pair (current
    layout), the legacy unprefixed pair, else the first ``*_depth.npy``
    pair in the folder (for folders without a known stem).
    """
    moge_dir = Path(moge_dir)
    candidates = []
    if stem:
        candidates.append((moge_dir / f"{stem}_depth.npy",
                           moge_dir / f"{stem}_camera_params.json"))
    candidates.append((moge_dir / "depth.npy", moge_dir / "camera_params.json"))
    for npy, params in candidates:
        if npy.is_file() and params.is_file():
            return npy, params
    hits = sorted(moge_dir.glob("*_depth.npy"))
    if hits:
        npy = hits[0]
        params = npy.with_name(
            npy.name[: -len("_depth.npy")] + "_camera_params.json")
        if params.is_file():
            return npy, params
    return None


def load_moge_output(moge_dir, stem=None):
    """Return ``(params, depth)`` from a run folder.

    Filename pair per find_moge_pair (prefixed, legacy, or the folder's
    single ``*_depth.npy`` pair). ``depth`` is float64 with shape
    ``(H, W)``; raises ValueError on a shape that does not match the JSON
    resolution.
    """
    pair = find_moge_pair(moge_dir, stem)
    if pair is None:
        raise FileNotFoundError(
            f"no <stem>_depth.npy + <stem>_camera_params.json pair "
            f"(or legacy depth.npy + camera_params.json) in {Path(moge_dir)}")
    npy, params_path = pair
    params = json.loads(params_path.read_text(encoding="utf-8"))
    depth = np.load(npy)
    if depth.ndim == 3:
        depth = depth[0]
    width, height = params["resolution"]
    if depth.shape != (height, width):
        raise ValueError(
            f"{npy.name} shape {depth.shape} does not match resolution "
            f"{(width, height)} of {params_path.name}")
    return params, depth.astype(np.float64)


def unproject_depth(params, depth):
    """Depth map -> Blender camera-space points, shape ``(H, W, 3)``.

    Blender camera convention: +X right, +Y up, looks down -Z. MoGe uses
    OpenCV (y down, z forward), so y and z are negated here.
    """
    height, width = depth.shape
    fx = params["intrinsics_px"]["fx"]
    fy = params["intrinsics_px"]["fy"]
    cx = params["intrinsics_px"]["cx"]
    cy = params["intrinsics_px"]["cy"]
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
    x = (cols - cx) * depth / fx
    y = (cy - rows) * depth / fy
    z = -depth
    return np.stack([x, y, z], axis=-1)


def _grid_indices(height, width, stride):
    # indexing="ij": output rows follow the first (height) axis; the default
    # "xy" would transpose the grid and swap the UV axes.
    rows, cols = np.meshgrid(
        np.arange(0, height, stride), np.arange(0, width, stride),
        indexing="ij")
    return rows, cols


def _point_in_polygon(us, vs, polygon):
    """Vectorized even-odd ray casting; returns a bool mask for (us, vs)."""
    inside = np.zeros(us.shape, dtype=bool)
    n = len(polygon)
    for i in range(n):
        u1, v1 = polygon[i]
        u2, v2 = polygon[(i + 1) % n]
        crosses = (v1 > vs) != (v2 > vs)
        with np.errstate(divide="ignore", invalid="ignore"):
            u_cross = (u2 - u1) * (vs - v1) / (v2 - v1) + u1
        inside ^= crosses & (us < u_cross)
    return inside


def build_depth_mesh(name, points_cam, camera_obj, stride=2, mask=None,
                     edge_tol=None, fx=None, fy=None):
    """Grid mesh from camera-space points, placed in world space.

    Vertices follow the camera transform, so the mesh aligns with the
    reference photo when seen from ``camera_obj``. UVs equal normalized
    pixel coordinates (top-left origin) for projective texturing.
    ``mask`` (bool over the full-resolution image) additionally drops
    vertices/faces (region cuts). Pixels with non-finite points are ALWAYS
    dropped and never emitted: textureless-sky divergence (Inf/NaN depth)
    must not become garbage vertices at the scene origin. Faces are kept
    only when ALL four corners are kept.
    ``edge_tol`` (with ``fx``/``fy`` in pixels) drops faces whose grid
    edges are over-stretched: a smooth surface keeps each edge near the
    lateral extent its depth implies (``stride / f * z``), while occlusion
    bridges and far-field noise spikes run far over it. The ratio is
    scale-free (measured: real geometry < 10, bridges/noise > 30).
    Returns the mesh datablock (linked object is the caller's job).
    """
    height, width = points_cam.shape[:2]
    rows, cols = _grid_indices(height, width, stride)
    sampled = points_cam[rows, cols]  # (gh, gw, 3)
    gh, gw = sampled.shape[:2]

    keep = np.isfinite(sampled).all(axis=-1)
    if mask is not None:
        keep &= mask[rows, cols]

    # Compact vertex list: only kept grid cells, indices remapped so the
    # dropped ones never reach from_pydata.
    vr, vc = np.nonzero(keep)
    index_of = -np.ones((gh, gw), dtype=np.int64)
    index_of[vr, vc] = np.arange(vr.size)
    matrix = np.array(camera_obj.matrix_world)
    world = (sampled.reshape(-1, 3)[keep.reshape(-1)]
             @ matrix[:3, :3].T + matrix[:3, 3])

    # Faces: quads whose four corners are all kept (vectorized).
    good = (keep[:-1, :-1] & keep[:-1, 1:] & keep[1:, :-1] & keep[1:, 1:])
    if edge_tol and fx and fy:
        # NB: Blender camera space looks down -Z, so z is NEGATIVE depth;
        # the stretch scale needs |z| (a signed z makes the threshold
        # negative and kills every face).
        depth = np.abs(sampled[..., 2])
        with np.errstate(invalid="ignore"):
            bad_h = (np.linalg.norm(sampled[:, 1:] - sampled[:, :-1], axis=-1)
                     > edge_tol * stride / fx
                     * np.maximum(depth[:, 1:], depth[:, :-1]))
            bad_v = (np.linalg.norm(sampled[1:, :] - sampled[:-1, :], axis=-1)
                     > edge_tol * stride / fy
                     * np.maximum(depth[1:, :], depth[:-1, :]))
        # a face dies when any of its four boundary edges is stretched
        good &= (~bad_h[:-1, :] & ~bad_h[1:, :]
                 & ~bad_v[:, :-1] & ~bad_v[:, 1:])
    rr, cc = np.nonzero(good)
    # Winding: TL -> BL -> BR -> TR is counter-clockwise seen from +Z,
    # the camera side (Blender looks down -Z), so polygon normals face
    # the photo. The image-row order TL->TR->BR->BL would be clockwise
    # and flip every normal.
    faces = np.stack([index_of[rr, cc], index_of[rr + 1, cc],
                      index_of[rr + 1, cc + 1], index_of[rr, cc + 1]],
                     axis=1)

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(world.tolist(), [], faces.tolist())
    mesh.validate()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        r, c = vr[loop.vertex_index], vc[loop.vertex_index]
        uv_layer.data[loop.index].uv = (
            c * stride / max(width - 1, 1),
            1.0 - r * stride / max(height - 1, 1))
    mesh.update()
    return mesh


def add_photo_material(mesh, image, name="Recon_photo"):
    """Emission material showing `image` through the mesh's UVs."""
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(texture.outputs["Color"], emission.inputs["Color"])
    material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    mesh.materials.clear()
    mesh.materials.append(material)
    return material


def _recon_collection():
    collection = bpy.data.collections.get(COLLECTION_NAME)
    if collection is None:
        collection = bpy.data.collections.new(COLLECTION_NAME)
    if collection.name not in [c.name for c in bpy.context.scene.collection.children]:
        bpy.context.scene.collection.children.link(collection)
    return collection


def reconstruct(moge_dir, camera=None, stride=2, image_name=None,
                edge_tol=None, stem=None):
    """Rebuild the reconstruction mesh from a MoGe-2 output folder.

    Idempotent: an existing ``MoGeRecon`` collection's objects are removed
    first. ``camera`` defaults to the scene camera (the MoGe-corrected one).
    ``edge_tol`` enables the over-stretched-edge checker (see
    ``build_depth_mesh``). ``stem`` picks the prefixed output pair.
    Returns the new object.
    """
    params, depth = load_moge_output(moge_dir, stem)
    camera = camera or bpy.context.scene.camera
    if camera is None or camera.type != "CAMERA":
        raise ValueError("no camera to place the reconstruction against")

    collection = _recon_collection()
    for obj in list(collection.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    points_cam = unproject_depth(params, depth)
    # Textureless sky can diverge to Inf/NaN in the model output: drop the
    # faces whose corners are not finite instead of unprojecting them to
    # infinite vertices (build_depth_mesh masks per-face on the corners).
    mesh = build_depth_mesh("MoGeRecon", points_cam, camera, stride=stride,
                            mask=np.isfinite(depth), edge_tol=edge_tol,
                            fx=params["intrinsics_px"]["fx"],
                            fy=params["intrinsics_px"]["fy"])
    obj = bpy.data.objects.new("MoGeRecon", mesh)
    collection.objects.link(obj)

    # Camera-lock the recon: the mesh is built in the camera frame, so
    # re-posing the camera afterwards (e.g. to lay the scene floor on world
    # XY) keeps it aligned with the photo. Compensated parenting preserves
    # the current world placement.
    obj.parent = camera
    obj.matrix_parent_inverse = camera.matrix_world.inverted()

    if image_name is not None:
        image = bpy.data.images.get(image_name)
        if image is None:
            raise ValueError(f"no image datablock named {image_name!r}")
        add_photo_material(mesh, image)
    return obj


def _region_material(name, color, roughness):
    """Named Principled material, created or reused by name."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        output = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def reconstruct_objects(moge_dir, regions, camera=None, stride=2,
                        edge_tol=None, stem=None):
    """Cut the reconstruction into named region objects with named materials.

    ``regions``: list of ``{"name", "polygon": [[u, v], ...], "material":
    {"name", "color", "roughness"}}`` with polygon vertices in image pixels
    (top-left origin). The first region containing a pixel wins, so cuts are
    exclusive. Objects replace previous ones with the same names; the blob
    object from ``reconstruct`` is left untouched. Each object is parented
    to the camera (compensated), like the blob.
    """
    params, depth = load_moge_output(moge_dir)
    camera = camera or bpy.context.scene.camera
    if camera is None or camera.type != "CAMERA":
        raise ValueError("no camera to place the reconstruction against")
    points_cam = unproject_depth(params, depth)
    height, width = depth.shape
    us, vs = np.meshgrid(np.arange(width, dtype=float),
                         np.arange(height, dtype=float))

    collection = _recon_collection()
    taken = np.zeros((height, width), dtype=bool)
    objects = []
    for region in regions:
        name = region["name"]
        mask = _point_in_polygon(us, vs, region["polygon"]) & ~taken
        taken |= mask
        old = bpy.data.objects.get(name)
        if old is not None:
            bpy.data.objects.remove(old, do_unlink=True)
        mesh = build_depth_mesh(name, points_cam, camera, stride=stride,
                                mask=mask, edge_tol=edge_tol,
                                fx=params["intrinsics_px"]["fx"],
                                fy=params["intrinsics_px"]["fy"])
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        mspec = region.get("material", {})
        obj.data.materials.append(_region_material(
            mspec.get("name", f"Mat_{name}"),
            tuple(mspec.get("color", (0.8, 0.8, 0.8))),
            float(mspec.get("roughness", 0.5))))
        obj.parent = camera
        obj.matrix_parent_inverse = camera.matrix_world.inverted()
        objects.append(obj)
    return objects


def make_anchors(moge_dir, camera=None, step_px=64):
    """Sparse 3D anchors sampled from the raw depth.

    Returns a JSON-ready dict: per anchor the pixel (top-left origin),
    metric depth, and camera/world-space xyz - usable for scale checks,
    PnP or model evaluation.
    """
    params, depth = load_moge_output(moge_dir)
    camera = camera or bpy.context.scene.camera
    points_cam = unproject_depth(params, depth)
    matrix = np.array(camera.matrix_world)
    height, width = depth.shape

    anchors = []
    for v in range(0, height, step_px):
        for u in range(0, width, step_px):
            point = points_cam[v, u]
            world = point @ matrix[:3, :3].T + matrix[:3, 3]
            anchors.append({
                "uv": [int(u), int(v)],
                "depth_m": round(float(depth[v, u]), 3),
                "xyz_cam": [round(float(c), 3) for c in point],
                "xyz_world": [round(float(c), 3) for c in world],
            })
    return {
        "source": str(Path(moge_dir).resolve()),
        "resolution": params["resolution"],
        "intrinsics_px": params["intrinsics_px"],
        "camera": {"name": camera.name,
                   "matrix_world": [[round(float(c), 4) for c in row]
                                    for row in matrix]},
        "step_px": step_px,
        "anchors": anchors,
    }


def _main():
    argv = sys.argv
    args = argv[argv.index("--") + 1:] if "--" in argv else []

    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moge-dir", required=True)
    parser.add_argument("--camera", default=None)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--edge-tol", type=float, default=None,
                        help="drop faces with over-stretched edges (ratio "
                             "vs local depth scale; ~20 is a sane middle)")
    parser.add_argument("--anchors", default=None, help="write anchors JSON here")
    parser.add_argument("--anchors-step", type=int, default=64)
    options = parser.parse_args(args)

    camera = bpy.data.objects.get(options.camera) if options.camera else None
    reconstruct(options.moge_dir, camera=camera, stride=options.stride,
                edge_tol=options.edge_tol)
    if options.anchors:
        payload = make_anchors(options.moge_dir, camera=camera,
                               step_px=options.anchors_step)
        Path(options.anchors).write_text(json.dumps(payload, indent=2))
    print("reconstruct_from_depth: done")


if __name__ == "__main__":
    _main()