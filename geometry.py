"""Cameras, rasterizing and visibility, in plain PyTorch. Nothing here imports ComfyUI.

Cameras are ComfyUI's own camera_info dicts (position, target, up, fov, zoom, cameraType, frustum), read the same way as the
native Render Mesh and Bake Texture From Views, so all of them can be mixed."""
import math

import torch


def xyz(value):
    return [float(value[k]) for k in "xyz"] if isinstance(value, dict) else [float(v) for v in value]


def as_dict(vector):
    return dict(zip("xyz", (float(v) for v in vector)))


def normalized(vector):
    return torch.nn.functional.normalize(vector, dim=-1, eps=1e-12)


# Meshes

def triangles(mesh, device="cpu", uvs=False):
    """The triangles of the first mesh of a MESH: positions [T,3,3], or UVs [T,3,2], where v goes down like the image rows."""
    faces = mesh.faces[0] if mesh.face_counts is None else mesh.faces[0, :int(mesh.face_counts[0])]
    if len(faces) == 0:
        raise ValueError("The mesh has no faces.")
    if uvs and mesh.uvs is None:
        raise ValueError("The mesh has no UVs. Unwrap it first.")
    return (mesh.uvs if uvs else mesh.vertices)[0].float().cpu()[faces.long().cpu()].to(device)


# Cameras

def camera_list(camera_info):
    """A camera_info is one camera, or a list of them (Create Camera Orbit, Batch Cameras)."""
    cameras = camera_info if isinstance(camera_info, list) else [camera_info]
    if not cameras or any(not isinstance(cam, dict) or "position" not in cam for cam in cameras):
        raise ValueError("There is no camera. If it comes from a 3D viewer, load the model in it and move the view once.")
    return cameras


def camera_axes(cam, device="cpu"):
    """(eye, right, up, back, half height, orthographic). The half height is the visible one: in world units for an
    orthographic camera, at distance 1 for a perspective one."""
    eye, target = (torch.tensor(xyz(cam.get(k) or (0, 0, 0)), device=device) for k in ("position", "target"))
    back = normalized(eye - target)
    up = normalized(torch.tensor(xyz(cam.get("up") or (0, 1, 0)), device=device))
    if abs(float(back @ up)) >= 0.99:  # looking straight up or down: the same fallback as the native nodes
        up = torch.tensor([0.0, 0.0, 1.0], device=device)
    right = normalized(torch.linalg.cross(up, back))
    zoom = max(float(cam.get("zoom") or 1), 1e-3)
    half = math.tan(math.radians(float(cam.get("fov") or 40)) / 2) / zoom
    orthographic = str(cam.get("cameraType", "")).lower().startswith("ortho")
    if orthographic:
        frustum = cam.get("frustum")
        half = (float(frustum["top"]) - float(frustum["bottom"])) / 2 / zoom if frustum else half * float((eye - target).norm())
    return eye, right, torch.linalg.cross(back, right), back, half, orthographic


def orbit_camera(cam, degrees):
    """The same camera, turned around its target like Create Camera Orbit does."""
    a = math.radians(degrees)
    turn = lambda v: (v[0] * math.cos(a) + v[2] * math.sin(a), v[1], v[2] * math.cos(a) - v[0] * math.sin(a))
    target = xyz(cam.get("target") or (0, 0, 0))
    offset = turn([p - t for p, t in zip(xyz(cam["position"]), target)])
    turned = {k: v for k, v in cam.items() if k not in ("quaternion", "useCustomUp")}
    return {**turned, "position": as_dict(o + t for o, t in zip(offset, target)), "up": as_dict(turn(xyz(cam.get("up") or (0, 1, 0))))}


def fit_cameras(mesh, camera_info, margin=1.08, aspect=1.0, whole_turn=False):
    """Orthographic cameras with the same directions, centred on the mesh and all with one framing that fits it."""
    points = triangles(mesh).reshape(-1, 3)
    center = (points.amin(0) + points.amax(0)) / 2
    points = points - center
    radius = float(points.norm(dim=-1).max())
    if not radius > 0:
        raise ValueError("The mesh has no size.")
    cameras = camera_list(camera_info)
    seen_from = [orbit_camera(cam, d) for cam in cameras for d in range(0, 360, 5)] if whole_turn else cameras
    half = 0.0
    for cam in seen_from:
        _, right, up, _, _, _ = camera_axes(cam)
        half = max(half, float((points @ right).abs().max()) / aspect, float((points @ up).abs().max()))
    half *= margin
    distance = 2 * radius + half
    fitted = []
    for cam in cameras:
        back = camera_axes(cam)[3]
        fitted.append({"position": as_dict(center + back * distance), "target": as_dict(center),
                       "up": as_dict(xyz(cam.get("up") or (0, 1, 0))), "zoom": 1.0, "cameraType": "orthographic",
                       "fov": math.degrees(2 * math.atan(half / distance)),
                       "frustum": {"left": -half * aspect, "right": half * aspect, "top": half, "bottom": -half}})
    return fitted if isinstance(camera_info, list) else fitted[0]


def to_mesh_space(cam, model):
    """A viewer camera, moved to the space of the original mesh by undoing the transform the viewer gave to the model."""
    if not model:
        return cam
    q = model["quaternion"]
    axis, w = torch.tensor([-float(q["x"]), -float(q["y"]), -float(q["z"])]), float(q["w"])
    turn = lambda v: v + 2 * w * torch.linalg.cross(axis, v) + 2 * torch.linalg.cross(axis, torch.linalg.cross(axis, v))
    scale, moved = torch.tensor(xyz(model["scale"])), torch.tensor(xyz(model["position"]))
    point = lambda v: as_dict(turn(torch.tensor(xyz(v)) - moved) / scale)
    result = {k: v for k, v in cam.items() if k not in ("quaternion", "useCustomUp")}
    result.update(position=point(cam["position"]), target=point(cam.get("target") or (0, 0, 0)),
                  up=as_dict(turn(torch.tensor(xyz(cam.get("up") or (0, 1, 0))))))
    if cam.get("frustum"):
        result["frustum"] = {k: float(v) / float(scale.abs().mean()) for k, v in cam["frustum"].items()}
    return result


def project(points, cam, height, width):
    """3D points [...,3] -> pixel positions [...,2] and nearness [...]. Nearness is larger for closer points and linear across
    a triangle on the image, for both kinds of camera. It is NaN behind a perspective camera."""
    eye, right, up, back, half, orthographic = camera_axes(cam, points.device)
    local = points - eye
    depth = -(local @ back)
    size = half if orthographic else half * torch.where(depth > 1e-6, depth, torch.nan)
    x = (local @ right / (size * width / height) + 1) / 2 * width
    y = (1 - local @ up / size) / 2 * height
    return torch.stack([x, y], -1), -depth if orthographic else 1 / torch.where(depth > 1e-6, depth, torch.nan)


# Rasterizing

def barycentric(corners, points):
    """Barycentric coordinates of 2D points [N,2] in 2D triangles [N,3,2]."""
    a, b, c = corners.unbind(1)
    area = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    d = points - c
    u = ((b[:, 1] - c[:, 1]) * d[:, 0] + (c[:, 0] - b[:, 0]) * d[:, 1]) / area
    v = ((c[:, 1] - a[:, 1]) * d[:, 0] + (a[:, 0] - c[:, 0]) * d[:, 1]) / area
    return torch.stack([u, v, 1 - u - v], -1)


def rasterize(corners, nearness, height, width, chunk=1 << 22):
    """Draws 2D triangles [T,3,2]. Returns the triangle at each pixel centre (-1 = none), the nearest one when `nearness` [T,3]
    is given, and that nearness (-inf = none)."""
    device = corners.device
    best = torch.full((height * width,), -torch.inf, device=device)
    ids = torch.full((height * width,), len(corners), dtype=torch.long, device=device)
    a, b, c = corners.unbind(1)
    area = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    limit = torch.tensor([width, height], device=device)
    low = torch.minimum(corners.amin(1).nan_to_num(0).floor().clamp_min(0), limit.float()).long()
    high = torch.minimum(corners.amax(1).nan_to_num(0).ceil().clamp_min(0), limit.float()).long()
    box = (high - low).clamp_min(0)
    box[~(area.abs() > 1e-8)] = 0  # also drops triangles with NaN
    counts = box[:, 0] * box[:, 1]
    keep = counts.nonzero()[:, 0]
    # The boxes of all triangles are unrolled into one list of (triangle, pixel) pairs, a few million at a time.
    group = (counts[keep].cumsum(0) - 1) // chunk
    for g in group.unique().tolist():
        faces = keep[group == g]
        pairs = torch.repeat_interleave(faces, counts[faces])
        first = torch.repeat_interleave(counts[faces].cumsum(0) - counts[faces], counts[faces])
        step = torch.arange(len(pairs), device=device) - first
        x, y = low[pairs, 0] + step % box[pairs, 0], low[pairs, 1] + step // box[pairs, 0]
        bary = barycentric(corners[pairs], torch.stack([x, y], -1) + 0.5)
        inside = (bary >= -1e-6).all(-1)
        pairs, pixel, bary = pairs[inside], (y * width + x)[inside], bary[inside]
        near = (bary * nearness[pairs]).sum(-1) if nearness is not None else torch.zeros(len(pairs), device=device)
        before = best.clone()
        best.scatter_reduce_(0, pixel, near, "amax")
        ids[best > before] = len(corners)
        wins = near == best[pixel]
        ids.scatter_reduce_(0, pixel[wins], pairs[wins], "amin")  # on a tie, the first triangle
    ids[ids == len(corners)] = -1
    return ids.reshape(height, width), best.reshape(height, width)


def silhouette(positions, cam, height, width):
    return rasterize(project(positions, cam, height, width)[0], None, height, width)[0] >= 0


def render_wireframe(positions, edges, cam, height, width, line_width, colors):
    """Flat surface with its edges drawn on it. edges [T,3]: False hides the edge opposite that corner. colors: surface, line and
    background, [3] each. Returns the image and where the mesh is."""
    corners, nearness = project(positions, cam, height, width)
    ids, _ = rasterize(corners, nearness, height, width)
    surface, line, background = colors
    image, drawn = background.expand(height, width, 3).clone(), ids >= 0
    faces = ids[drawn]
    y, x = drawn.nonzero(as_tuple=True)
    t = corners[faces]
    bary = barycentric(t, torch.stack([x, y], -1) + 0.5)
    # Distance in pixels from each pixel to each edge of its triangle.
    ab, ac = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area = (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).abs()[:, None]
    length = torch.stack([(t[:, (k + 1) % 3] - t[:, (k + 2) % 3]).norm(dim=-1) for k in range(3)], -1)
    distance = torch.where(edges[faces], bary * area / length.clamp_min(1e-10), torch.inf).amin(-1)
    cover = (distance - line_width / 2 + 0.5).clamp(0, 1)[:, None] if line_width > 0 else 1.0
    image[drawn] = surface * cover + line * (1 - cover)
    return image, drawn


def look_at_points(positions, cam, points, normals, faces, height, width):
    """How a camera sees points of the surface: their pixel positions [N,2], how directly it faces them [N] (1 = straight on,
    0 or less = from behind) and whether they are visible [N].

    A point is visible when its own triangle is the one drawn at its pixel. Next to triangle borders that test is too strict, so
    a point at the same distance also counts; the tolerance grows as the surface tilts away."""
    corners, nearness = project(positions, cam, height, width)
    ids, nearest = rasterize(corners, nearness, height, width)
    xy, near = project(points, cam, height, width)
    eye, _, _, back, half, orthographic = camera_axes(cam, points.device)
    facing = (normals * (back if orthographic else normalized(eye - points))).sum(-1)
    inside = ((xy >= 0) & (xy < xy.new_tensor([width, height]))).all(-1)
    pixel = xy.nan_to_num(0).floor().long()
    ix, iy = pixel[:, 0].clamp(0, width - 1), pixel[:, 1].clamp(0, height - 1)
    tolerance = 4 * half / height / facing.clamp_min(0.1)  # two pixels, up to ten times more on tilted surface
    there = nearest[iy, ix]
    distance = (near - there).abs() if orthographic else (1 / near - 1 / there).abs() * near  # in units of that tolerance
    same = (ids[iy, ix] == faces) | ((ids[iy, ix] >= 0) & (distance < tolerance) & (facing > 0))
    return xy, facing, inside & same


def sample(image, xy):
    """Bilinear lookup of an image [H,W,C] at pixel positions [N,2]."""
    height, width, _ = image.shape
    grid = xy / xy.new_tensor([width, height]) * 2 - 1
    return torch.nn.functional.grid_sample(image.movedim(-1, 0)[None], grid[None, None], mode="bilinear", padding_mode="border",
                                           align_corners=False)[0, :, 0].T
