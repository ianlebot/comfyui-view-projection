"""Images of a mesh and the cameras they belong to: finding the true cameras, laying the images on the mesh, matching their
colours and cleaning their edges. Nothing here imports ComfyUI. Images are [H,W,3] tensors from 0 to 1."""
import numpy as np
from scipy import ndimage
import torch

try:
    from . import geometry
except ImportError:  # the tests run it without ComfyUI
    import geometry


# Finding the camera of an image

def opencv():
    try:
        import cv2
    except ImportError as error:
        raise ImportError("This node needs OpenCV: python -m pip install opencv-python-headless") from error
    return cv2


def small_size(height, width, longest):
    scale = longest / max(height, width)
    return max(1, round(height * scale)), max(1, round(width * scale))


def overlap(a, b):
    """1 = the same shape, 0 = nothing in common (intersection over union)."""
    return float((a & b).sum() / max(int((a | b).sum()), 1))


def find_subject(image, expected, band=0.06):
    """The mesh in an image, on any background. GrabCut learns the colours of the image itself. Far inside the expected
    silhouette it is surely the subject, and far outside surely the background. In the band between, it starts from the expected
    side of the outline and decides."""
    cv2 = opencv()
    height, width = expected.shape
    pixels = (image[..., :3].float().clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    small = cv2.cvtColor(cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    shape = expected.cpu().numpy().astype(np.uint8)
    kernel = np.ones((int(max(height, width) * band) | 1,) * 2, np.uint8)
    labels = np.where(shape > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[cv2.erode(shape, kernel) > 0] = cv2.GC_FGD
    labels[cv2.dilate(shape, kernel) == 0] = cv2.GC_BGD
    if not shape.any() or not (labels == cv2.GC_BGD).any():
        raise ValueError("The mesh fills the whole image or is out of it, so its silhouette can't be compared.")
    cv2.setRNGSeed(0)  # the same image always gives the same silhouette
    cv2.grabCut(small, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    return torch.from_numpy((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).to(expected.device)


def subject(positions, image, cam, size, mask):
    """The silhouette of the mesh as it is in the image: the given mask, or found in the image."""
    if mask is None:
        return find_subject(image, geometry.silhouette(positions, cam, *size))
    return torch.nn.functional.interpolate(mask[None, None].float(), size=size, mode="area")[0, 0].to(positions.device) > 0.5


def match_camera(positions, image, cam, search_degrees, mask=None, longest=384):
    """The camera, turned up to +-search_degrees around its target, whose silhouette fits the image best. Returns it with the
    correction in degrees, the match and the subject of the image [H,W]."""
    size = small_size(*image.shape[:2], longest)
    observed = subject(positions, image, cam, size, mask)

    def best(offsets):
        scores = [overlap(observed, geometry.silhouette(positions, geometry.orbit_camera(cam, d), *size)) for d in offsets]
        k = max(range(len(offsets)), key=lambda i: (scores[i], -abs(offsets[i])))  # on a tie, the smallest correction
        return float(offsets[k]), scores[k]

    coarse, _ = best(np.arange(-search_degrees, search_degrees + 1e-6, 1.0))
    offset, match = best(coarse + np.arange(-0.75, 0.76, 0.25))
    if mask is None:  # found on a small copy of the image
        mask = torch.nn.functional.interpolate(observed[None, None].float(), size=image.shape[:2], mode="bilinear")[0, 0] > 0.5
    return geometry.orbit_camera(cam, offset), offset, match, mask.float().cpu()


def align_image(positions, image, cam, mask=None, longest=512):
    """Moves and stretches the image slightly so its subject falls on the mesh. The image comes back unchanged when that doesn't
    improve the match. Returns it with the match."""
    cv2 = opencv()
    height, width = image.shape[:2]
    size = small_size(height, width, longest)
    observed = subject(positions, image, cam, size, mask).cpu().numpy()
    target = geometry.silhouette(positions, cam, *size).cpu().numpy()
    before = overlap(observed, target)
    blurred = [cv2.GaussianBlur(a.astype(np.float32), (0, 0), 2) for a in (target, observed)]
    try:
        _, warp = cv2.findTransformECC(*blurred, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:  # it did not converge
        return image, before
    inverse = cv2.WARP_INVERSE_MAP
    after = overlap(cv2.warpAffine(observed.astype(np.float32), warp, size[::-1], flags=cv2.INTER_LINEAR | inverse) > 0.5, target)
    # A real offset is small. Anything bigger means it followed something else.
    if after <= before or abs(np.linalg.det(warp[:, :2]) - 1) > 0.05 or np.abs(warp[:, 2]).max() > longest * 0.05:
        return image, before
    warp[:, 2] *= max(height, width) / longest
    moved = cv2.warpAffine(image.float().cpu().numpy(), warp, (width, height), flags=cv2.INTER_LANCZOS4 | inverse,
                           borderMode=cv2.BORDER_REPLICATE)
    return torch.from_numpy(moved).clamp(0, 1), after


# Matching the colours

def to_linear(c):
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c.clamp_min(0) ** (1 / 2.4) - 0.055)


def surface_points(positions, count=100_000):
    """Points spread evenly over the surface, always the same ones: positions, normals and triangles."""
    cross = torch.linalg.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    area = cross.norm(dim=-1).double().cpu().cumsum(0)
    generator = torch.Generator().manual_seed(0)
    faces = torch.searchsorted(area, torch.rand(count, generator=generator, dtype=torch.double) * area[-1]).clamp_max(len(area) - 1)
    a, b = torch.rand(2, count, 1, generator=generator)
    outside = a + b > 1
    a, b = (torch.where(outside, 1 - w, w).to(positions.device) for w in (a, b))
    faces = faces.to(positions.device)
    t = positions[faces]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0]), geometry.normalized(cross)[faces], faces


def match_colors(positions, images, cameras, min_facing=0.45, min_points=200):
    """Scales the red, green and blue of each image so they agree where they show the same surface. All the pairs are solved
    together, so errors don't pile up from view to view. The first image is the reference and doesn't change."""
    points, normals, faces = surface_points(positions)
    linear, sees, colors = [to_linear(image.to(positions.device).float()) for image in images], [], []
    for image, cam in zip(linear, cameras):
        xy, facing, visible = geometry.look_at_points(positions, cam, points, normals, faces, *image.shape[:2])
        sees.append(visible & (facing > min_facing))
        colors.append(geometry.sample(image, xy.nan_to_num(0)))
    count = len(images)
    # One equation per pair: log gain i - log gain j = log(mean j / mean i), weighted by the surface they share.
    rows, targets = [], []
    for i in range(count):
        for j in range(i):
            shared = sees[i] & sees[j]
            if int(shared.sum()) >= min_points:
                weight = float(shared.float().mean()) ** 0.5
                row = torch.zeros(count)
                row[i], row[j] = weight, -weight
                rows.append(row)
                targets.append(weight * (colors[j][shared].mean(0).clamp_min(1e-4) / colors[i][shared].mean(0).clamp_min(1e-4)).log().cpu())
    if not rows:
        return list(images)
    keep = 0.05 * torch.eye(count)[1:]  # without a reason to change, a gain stays near 1
    system = torch.cat([torch.stack(rows), keep])[:, 1:]
    log_gain = torch.linalg.lstsq(system, torch.cat([torch.stack(targets), torch.zeros(count - 1, 3)])).solution
    gains = log_gain.exp().to(positions.device)
    return [images[0]] + [to_srgb((image * gain).clamp(0, 1)) for image, gain in zip(linear[1:], gains)]


# Cleaning the edges

def clean_edges(image, mask, trim=3, bleed=12):
    """Repaints the outline of the subject, `trim` pixels inwards and `bleed` outwards, with the nearest colour from inside it."""
    subject = mask.float()
    if subject.shape != image.shape[:2]:
        subject = torch.nn.functional.interpolate(subject[None, None], size=image.shape[:2], mode="bilinear")[0, 0]
    subject = subject.cpu().numpy() > 0.5
    inside = ndimage.distance_transform_edt(subject) > trim if not subject.all() else subject
    if not inside.any():
        return image
    nearest = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    edge = ~inside & (subject | (ndimage.distance_transform_edt(~subject) <= bleed))
    pixels = np.array(image.float().cpu())
    pixels[edge] = pixels[nearest[0][edge], nearest[1][edge]]
    return torch.from_numpy(pixels)
