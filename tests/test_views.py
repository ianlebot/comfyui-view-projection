"""Checks the cameras, the wireframe and the 360 steps without a GPU, a model, Blender or ComfyUI:  python tests/test_views.py"""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geometry
import views

CAPYBARA = Path(__file__).resolve().parent.parent / "examples/capybara/capybara.obj"


def make_mesh(positions):
    """Triangles [T,3,3] as something that looks like a ComfyUI MESH."""
    positions = torch.tensor(positions).float()
    vertices = positions.reshape(1, -1, 3)
    return SimpleNamespace(vertices=vertices, uvs=vertices[..., :2] / 2 + 0.5, face_counts=None, faces=torch.arange(len(positions) * 3).reshape(1, -1, 3))


def load_capybara():
    vertices, positions = [], []
    for line in CAPYBARA.read_text().splitlines():
        kind, *values = line.split() or [""]
        if kind == "v":
            vertices.append([float(v) for v in values[:3]])
        elif kind == "f":
            polygon = [vertices[int(value.split("/")[0]) - 1] for value in values]
            positions += [[polygon[0], polygon[k], polygon[k + 1]] for k in range(1, len(polygon) - 1)]
    return make_mesh(positions)


def camera(yaw, height, distance=10.0, **more):
    y, h = math.radians(yaw), math.radians(height)
    position = (distance * math.cos(h) * math.sin(y), distance * math.sin(h), distance * math.cos(h) * math.cos(y))
    return {"position": geometry.as_dict(position), "target": geometry.as_dict((0, 0, 0)), "fov": 35, "zoom": 1.0,
            "cameraType": "orthographic", **more}


def paint(points):
    """A colour for every 3D position: soft waves, so an image laid in the wrong place shows the wrong colour."""
    return 0.5 + 0.27 * torch.sin(points * points.new_tensor([3.4, 4.7, 4.0]) + points.new_tensor([0, 1, 2]))


def perfect_image(positions, cam, height, width):
    """What a perfect model would paint from this camera, on white."""
    corners, nearness = geometry.project(positions, cam, height, width)
    ids, near = geometry.rasterize(corners, nearness, height, width)
    eye, right, up, back, half, orthographic = geometry.camera_axes(cam)
    y, x = torch.meshgrid(torch.arange(height) + 0.5, torch.arange(width) + 0.5, indexing="ij")
    x, y = ((x / width * 2 - 1) * half * width / height)[..., None], ((1 - y / height * 2) * half)[..., None]
    depth = (-near if orthographic else 1 / near)[..., None].nan_to_num(0, 0, 0)
    points = eye + (right * x + up * y) * (1 if orthographic else depth) - back * depth
    return torch.where((ids >= 0)[..., None], paint(points), 1.0)


def color_error(positions, images, cameras):
    """What the images put on the surface against the true colours, where each camera sees it well. Mean and 95 %, of 255."""
    points, normals, faces = views.surface_points(positions)
    wrong = []
    for image, cam in zip(images, cameras):
        xy, facing, visible = geometry.look_at_points(positions, cam, points, normals, faces, *image.shape[:2])
        good = visible & (facing > 0.45)
        wrong.append((geometry.sample(image.float(), xy[good]) - paint(points[good])).abs().mean(-1) * 255)
    wrong = torch.cat(wrong)
    return wrong.mean().item(), wrong.quantile(0.95).item()


def test_hidden_surface():
    # Two parallel squares facing the camera, the second one hidden behind the first.
    square = lambda z: np.array([(-1, -1, z), (1, -1, z), (1, 1, z), (-1, 1, z)], float)[[[0, 1, 2], [0, 2, 3]]]
    mesh = make_mesh(np.concatenate([square(1), square(-1)]))
    points, normals = torch.tensor([[0.3, 0.2, 1], [0.3, 0.2, -1]]), torch.tensor([[0.0, 0, 1]] * 2)
    for cam in (geometry.fit_cameras(mesh, camera(0, 0)), camera(0, 0, 6, cameraType="perspective")):
        _, _, visible = geometry.look_at_points(geometry.triangles(mesh), cam, points, normals, torch.tensor([0, 2]), 256, 256)
        assert visible.tolist() == [True, False], "the hidden square must not be seen"


def test_wireframe():
    mesh = make_mesh([[(-1, -1, 0), (1, -1, 0), (1, 1, 0)], [(-1, -1, 0), (1, 1, 0), (-1, 1, 0)]])
    positions = geometry.triangles(mesh)
    cam, colors = geometry.fit_cameras(mesh, camera(0, 0)), [torch.ones(3) * c for c in (0.7, 0.0, 1.0)]
    every, _ = geometry.render_wireframe(positions, torch.ones(2, 3, dtype=torch.bool), cam, 200, 200, 2, colors)
    quads, _ = geometry.render_wireframe(positions, torch.tensor([[True, False, True], [True, True, False]]), cam, 200, 200, 2, colors)
    assert every[100, 99, 0] < 0.1 and abs(quads[100, 99, 0] - 0.7) < 1e-5, "the diagonal of the quad must hide when asked"
    assert quads[:, 100, 0].min() < 0.1 and quads[2, 2, 0] == 1, "the border or the background is wrong"


def test_viewer_transform():
    # The viewer turned the model 90 degrees, made it twice as big and moved it. Seen from +X there, it is seen from the front here.
    half = math.sqrt(0.5)
    model = {"position": geometry.as_dict((1, 2, 3)), "quaternion": {"x": 0, "y": half, "z": 0, "w": half}, "scale": geometry.as_dict((2, 2, 2))}
    cam = {**camera(0, 0), "position": geometry.as_dict((11, 2, 3)), "target": geometry.as_dict((1, 2, 3))}
    moved = geometry.to_mesh_space(cam, model)
    assert np.allclose(geometry.xyz(moved["position"]), (0, 0, 5), atol=1e-5) and np.allclose(geometry.xyz(moved["target"]), 0, atol=1e-5)


def test_cameras():
    """Any shape of image and both kinds of camera give the true colours back."""
    mesh = load_capybara()
    positions = geometry.triangles(mesh)
    wide = geometry.fit_cameras(mesh, camera(8.5, 10.5), aspect=1.5)
    for name, cam, height, width in (("orthographic, 768x1152", wide, 768, 1152),
                                     ("perspective, 1024x1024", camera(30, 20, 7, cameraType="perspective"), 1024, 1024)):
        mean, worst = color_error(positions, [perfect_image(positions, cam, height, width)], [cam])
        print(f"one view, {name}: colour error {mean:.2f} mean, {worst:.2f} at 95 % (of 255)")
        assert worst < 2


def test_uv_mask():
    mesh = make_mesh([[(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0)], [(-0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]])  # a quarter of the texture
    mask = geometry.rasterize(geometry.triangles(mesh, uvs=True) * 64, None, 64, 64)[0] >= 0
    assert mask[16:48, 16:48].all() and mask.sum() == 32 * 32, "the UV island is not where it should be"


def test_clean_edges():
    y, x = torch.meshgrid(torch.arange(100), torch.arange(100), indexing="ij")
    subject = (x - 50) ** 2 + (y - 50) ** 2 < 900
    image = torch.where(((x - 50) ** 2 + (y - 50) ** 2 < 784)[..., None], torch.tensor([0.0, 1, 0]), 0.6)  # grey two pixels inside
    clean = views.clean_edges(image, subject.float(), trim=3, bleed=5)
    assert (clean[subject] == torch.tensor([0.0, 1, 0])).all() and torch.allclose(clean[50, 83], torch.tensor([0.0, 1, 0])), "grey is left"
    assert (clean[50, 90] == image[50, 90]).all(), "the background far away must stay"


def test_turn(frames=124, size=768, count=8, ahead=1.5, speed=1.02):
    """A whole round trip with a badly behaved video: it starts `ahead` frames early, runs faster than the control video, sits
    3 pixels low and slightly small, and each view has its own brightness."""
    import cv2
    mesh = load_capybara()
    positions = geometry.triangles(mesh)
    first = geometry.fit_cameras(mesh, camera(8.5, 10.5), margin=1.12, whole_turn=True)
    turn = [geometry.orbit_camera(first, 360 * t / frames) for t in range(frames)]
    picks = [round(j * frames / count) for j in range(count)]
    expected = [turn[t] for t in picks]
    drift = [360 * (t * (speed - 1) + ahead) / frames for t in picks]
    video = []
    for k, cam in enumerate(expected):
        image = perfect_image(positions, geometry.orbit_camera(cam, drift[k]), size, size)
        shift = np.array([[1.006, 0, -2.3], [0, 1.006, -5.3]], np.float32)
        image = cv2.warpAffine(image.numpy(), shift, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(1, 1, 1))
        background = (image > 0.999).all(-1, keepdims=True)
        video.append(torch.from_numpy(np.where(background, 1, image * (1 if k == 0 else 0.94 + 0.02 * (k % 5))).astype(np.float32)))

    found = [views.match_camera(positions, image, cam, 12) for image, cam in zip(video, expected)]
    errors = [abs(offset - true) for (_, offset, _, _), true in zip(found, drift)]
    print(f"360, angles: the video is off by {np.mean(drift):.2f} mean, {max(drift):.2f} worst; after matching {np.mean(errors):.2f} mean, "
          f"{max(errors):.2f} worst (degrees)")
    cameras = [cam for cam, _, _, _ in found]
    assert all(mask.shape == (size, size) for _, _, _, mask in found), "the masks must have the size of the images"
    aligned = [views.align_image(positions, image, cam)[0] for image, cam in zip(video, cameras)]
    evened = views.match_colors(positions, aligned, cameras)
    perfect = [perfect_image(positions, cam, size, size) for cam in expected]
    results = {"as it comes": color_error(positions, video, expected), "+ matched cameras": color_error(positions, video, cameras),
               "+ aligned": color_error(positions, aligned, cameras), "+ matched colors": color_error(positions, evened, cameras),
               "a perfect video": color_error(positions, perfect, expected)}
    for name, (mean, worst) in results.items():
        print(f"360, {name}: colour error {mean:.2f} mean, {worst:.2f} at 95 % (of 255)")
    assert max(errors) < 2, "the angles were not found"
    assert results["+ matched colors"][0] < results["as it comes"][0] / 3


if __name__ == "__main__":
    for test in (test_hidden_surface, test_wireframe, test_viewer_transform, test_cameras, test_uv_mask, test_clean_edges, test_turn):
        test()
    print("OK")
