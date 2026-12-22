"""Small nodes to paint a mesh from images. They only use ComfyUI's own types, so they mix with the native 3D nodes."""
import json
from pathlib import Path
import tempfile

import comfy.model_management
import comfy.utils
from comfy_api.latest import IO, Types
import folder_paths
import numpy as np
import torch

from . import geometry, views
from .blender import run_blender

CATEGORY = "3d/view projection"
MASK_TIP = "Optional: the subject of each image in white. Without it, the node finds the subject by itself."


def device():
    return comfy.model_management.get_torch_device()


def paired_cameras(images, camera_info):
    cameras = geometry.camera_list(camera_info)
    if len(images) != len(cameras):
        raise ValueError(f"There are {len(images)} images and {len(cameras)} cameras. Connect one image per camera, in the same order.")
    return cameras


def each_mask(mask, count):
    """One mask per image, repeating a single one. None for each image without a mask."""
    if mask is None:
        return [None] * count
    mask = mask if mask.ndim == 3 else mask[None]
    if len(mask) not in (1, count):
        raise ValueError(f"There are {len(mask)} masks and {count} images.")
    return [mask[min(i, len(mask) - 1)] for i in range(count)]


class LoadMeshWithBlender(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionLoadMeshWithBlender",
            display_name="Load Mesh with Blender",
            category=CATEGORY,
            search_aliases=["fbx to mesh", "import fbx", "quads", "polygon edges", "file 3d to mesh"],
            description="Reads a 3D file with Blender and gives a MESH. Use it for FBX, which Get 3D Components can't open, or to keep "
                        "the real polygon edges, so Render Wireframe draws quads as quads. Needs Blender. Materials are not read.",
            inputs=[IO.MultiType.Input("model_3d", types=[IO.File3DAny, IO.File3DFBX, IO.File3DOBJ, IO.File3DGLB, IO.File3DGLTF],
                                       tooltip="FBX, OBJ, GLB or GLTF. The file is never changed.")],
            outputs=[IO.Mesh.Output(display_name="mesh")],
        )

    @classmethod
    def execute(cls, model_3d):
        temp = Path(folder_paths.get_temp_directory())
        temp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp) as folder:
            source = model_3d.get_source() if model_3d.is_disk_backed else model_3d.save_to(str(Path(folder) / f"mesh.{model_3d.format}"))
            run_blender(folder, source=str(Path(source).resolve()), destination=str(Path(folder) / "mesh.npz"))
            with np.load(Path(folder) / "mesh.npz") as data:
                vertices, uvs, edges = (torch.from_numpy(data[k]) for k in ("vertices", "uvs", "edges"))
        mesh = Types.MESH(vertices=vertices[None], faces=torch.arange(len(vertices)).reshape(1, -1, 3), uvs=uvs[None] if len(uvs) else None)
        # A MESH only has triangles. This extra says which of their edges are real; nodes that don't know it ignore it.
        mesh.polygon_edges = edges
        return IO.NodeOutput(mesh)


class LockViewerCamera(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionLockViewerCamera",
            display_name="Lock Viewer Camera",
            category=CATEGORY,
            search_aliases=["lock view", "freeze camera", "save camera", "viewport camera"],
            description="Saves the camera of a 3D viewer in the workflow. Turn the model until you like the view and press Lock view: from "
                        "then on, moving the viewer doesn't change it. Unlocked, it follows the viewer.",
            inputs=[
                IO.Load3DCamera.Input("camera_info", optional=True, tooltip="From Load 3D or Preview 3D."),
                IO.Load3DModelInfo.Input("model_3d_info", optional=True, tooltip="From the same viewer. If you moved or turned the model "
                                         "there, the camera comes out in the space of the original mesh."),
                IO.String.Input("saved_view", default="", tooltip="Written by the buttons. Empty = follow the viewer."),
            ],
            outputs=[IO.Load3DCamera.Output(display_name="camera_info")],
        )

    @classmethod
    def execute(cls, saved_view="", camera_info=None, model_3d_info=None):
        if saved_view.strip():
            try:
                saved = json.loads(saved_view)
                camera_info, model_3d_info = saved["camera_info"], saved.get("model_3d_info")
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError("The saved view can't be read. Press Lock view again.") from error
        cameras = [geometry.to_mesh_space(cam, model_3d_info[0] if model_3d_info else None) for cam in geometry.camera_list(camera_info)]
        return IO.NodeOutput(cameras if isinstance(camera_info, list) else cameras[0])


class FitCameraToMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionFitCameraToMesh",
            display_name="Fit Camera to Mesh",
            category=CATEGORY,
            search_aliases=["frame mesh", "zoom to fit", "center camera", "orthographic camera"],
            description="Keeps the direction of a camera and frames the mesh with it: centered, without perspective, as big as it fits. "
                        "Several cameras share one framing, so the mesh keeps its size between them.",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Load3DCamera.Input("camera_info", tooltip="One camera or a list."),
                IO.Float.Input("margin", default=1.08, min=1.0, max=4.0, step=0.01, tooltip="Room around the mesh. 1 = it touches the border."),
                IO.Boolean.Input("room_to_turn", default=False, tooltip="Leave room for the camera to go all the way around the mesh. "
                                                                        "Turn it on before a Create Camera Orbit."),
                IO.Float.Input("aspect", default=1.0, min=0.1, max=10.0, step=0.01, advanced=True, tooltip="Width / height of the images you will render."),
            ],
            outputs=[IO.Load3DCamera.Output(display_name="camera_info")],
        )

    @classmethod
    def execute(cls, mesh, camera_info, margin, room_to_turn, aspect=1.0):
        return IO.NodeOutput(geometry.fit_cameras(mesh, camera_info, margin, aspect, room_to_turn))


class RenderWireframe(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionRenderWireframe",
            display_name="Render Wireframe",
            category=CATEGORY,
            search_aliases=["mesh wireframe", "wireframe render", "control video", "topology", "turntable"],
            description="Draws the mesh as a flat surface with its edges, one image per camera. Hidden lines stay hidden.",
            inputs=[
                IO.Mesh.Input("mesh", tooltip="From Load Mesh with Blender, only the real polygon edges are drawn. Otherwise, every triangle."),
                IO.Load3DCamera.Input("camera_info", tooltip="One camera, or a list from Create Camera Orbit."),
                IO.Int.Input("width", default=1024, min=16, max=8192, step=8),
                IO.Int.Input("height", default=1024, min=16, max=8192, step=8),
                IO.Float.Input("line_width", default=1.25, min=0.0, max=20.0, step=0.01, tooltip="In pixels. 0 = no lines."),
                IO.Color.Input("surface", default="#b3bfbf"),
                IO.Color.Input("line", default="#000000"),
                IO.Color.Input("background", default="#ffffff"),
            ],
            outputs=[IO.Image.Output(display_name="images"), IO.Mask.Output(display_name="mask", tooltip="White where the mesh is.")],
        )

    @classmethod
    def execute(cls, mesh, camera_info, width, height, line_width, surface, line, background):
        positions = geometry.triangles(mesh, device())
        edges = getattr(mesh, "polygon_edges", None)
        if edges is None or len(edges) != len(positions):
            edges = torch.ones((len(positions), 3), dtype=torch.bool)
        edges = edges.to(positions.device)
        colors = [torch.tensor([int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)], device=positions.device) for c in (surface, line, background)]
        cameras = geometry.camera_list(camera_info)
        progress = comfy.utils.ProgressBar(len(cameras))
        images, masks = [], []
        for cam in cameras:
            comfy.model_management.throw_exception_if_processing_interrupted()
            image, mask = geometry.render_wireframe(positions, edges, cam, height, width, line_width, colors)
            images.append(image.cpu())
            masks.append(mask.float().cpu())
            progress.update(1)
        return IO.NodeOutput(torch.stack(images), torch.stack(masks))


class SelectViews(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionSelectViews",
            display_name="Select Views",
            category=CATEGORY,
            search_aliases=["pick frames", "every nth frame", "subsample video", "split turntable"],
            description="Takes a few images with their cameras, evenly spaced from the first one. For example, 8 views of a turntable video.",
            inputs=[
                IO.Image.Input("images", tooltip="One image per camera, like the frames of a video."),
                IO.Load3DCamera.Input("camera_info", tooltip="One camera per image, in the same order."),
                IO.Int.Input("count", default=8, min=1, max=4096, tooltip="How many to take. If there are fewer, you get them all."),
            ],
            outputs=[IO.Image.Output(display_name="images"), IO.Load3DCamera.Output(display_name="camera_info")],
        )

    @classmethod
    def execute(cls, images, camera_info, count):
        cameras = paired_cameras(images, camera_info)
        count = min(count, len(cameras))
        picks = [round(i * len(cameras) / count) for i in range(count)]
        return IO.NodeOutput(images[picks], [cameras[i] for i in picks])


class MatchCamerasToImages(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionMatchCamerasToImages",
            display_name="Match Cameras to Images",
            category=CATEGORY,
            search_aliases=["camera tracking", "silhouette match", "turntable sync", "fix drift", "camera pose"],
            description="Finds the angle each image really has. A video model never follows a turntable exactly, so each camera is turned "
                        "around the mesh until its silhouette fits the image. It works with the frames of any video model.",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Image.Input("images"),
                IO.Load3DCamera.Input("camera_info", tooltip="The camera each image should have."),
                IO.Float.Input("search_degrees", default=12.0, min=1.0, max=180.0, step=0.5, tooltip="How far to look from that angle, to both sides."),
                IO.Float.Input("min_match", default=0.9, min=0.0, max=1.0, step=0.01, tooltip="Images that fit the mesh worse than this are "
                                                                                              "left out. 1 = the same silhouette, 0 = keep them all."),
                IO.Mask.Input("mask", optional=True, tooltip=MASK_TIP),
            ],
            outputs=[IO.Image.Output(display_name="images", tooltip="The images that fit."),
                     IO.Load3DCamera.Output(display_name="camera_info", tooltip="Their real cameras."),
                     IO.Mask.Output(display_name="mask", tooltip="The subject of those images: your mask, or the one the node found."),
                     IO.String.Output(display_name="report", tooltip="The correction and the match of every image.")],
        )

    @classmethod
    def execute(cls, mesh, images, camera_info, search_degrees, min_match, mask=None):
        positions = geometry.triangles(mesh, device())
        cameras = paired_cameras(images, camera_info)
        progress = comfy.utils.ProgressBar(len(images))
        kept, matched, masks, report = [], [], [], []
        for i, subject in enumerate(each_mask(mask, len(images))):
            comfy.model_management.throw_exception_if_processing_interrupted()
            cam, offset, match, found = views.match_camera(positions, images[i], cameras[i], search_degrees, subject)
            report.append(f"image {i + 1}: {offset:+.2f} degrees, match {match:.3f}" + (", left out" if match < min_match else ""))
            if match >= min_match:
                kept.append(i)
                matched.append(cam)
                masks.append(found)
            progress.update(1)
        if not kept:
            raise ValueError("No image fits the mesh. Check that they show it from around these cameras.\n" + "\n".join(report))
        return IO.NodeOutput(images[kept], matched, torch.stack(masks), "\n".join(report))


class AlignImagesToMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionAlignImagesToMesh",
            display_name="Align Images to Mesh",
            category=CATEGORY,
            search_aliases=["register image", "fix offset", "warp to silhouette", "snap to mesh"],
            description="Moves and stretches each image a few pixels, so it falls exactly on the mesh. An image that already fits, or that "
                        "is too far off, stays as it is.",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Image.Input("images"),
                IO.Load3DCamera.Input("camera_info", tooltip="The camera of each image."),
                IO.Mask.Input("mask", optional=True, tooltip=MASK_TIP),
            ],
            outputs=[IO.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, mesh, images, camera_info, mask=None):
        positions = geometry.triangles(mesh, device())
        cameras = paired_cameras(images, camera_info)
        progress = comfy.utils.ProgressBar(len(images))
        aligned = []
        for image, cam, subject in zip(images, cameras, each_mask(mask, len(images))):
            comfy.model_management.throw_exception_if_processing_interrupted()
            aligned.append(views.align_image(positions, image[..., :3], cam, subject)[0].cpu())
            progress.update(1)
        return IO.NodeOutput(torch.stack(aligned))


class MatchColorsBetweenViews(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionMatchColorsBetweenViews",
            display_name="Match Colors Between Views",
            category=CATEGORY,
            search_aliases=["color correction", "match brightness", "multiview color", "remove seams", "exposure"],
            description="Evens out the brightness and tint of the images, so they agree where they show the same surface. The first image is the "
                        "reference and stays as it is. Use it before Bake Texture From Views, so the views don't look like patches.",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Image.Input("images"),
                IO.Load3DCamera.Input("camera_info", tooltip="The camera of each image."),
            ],
            outputs=[IO.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, mesh, images, camera_info):
        positions = geometry.triangles(mesh, device())
        cameras = paired_cameras(images, camera_info)
        return IO.NodeOutput(torch.stack([image.cpu() for image in views.match_colors(positions, list(images[..., :3]), cameras)]))


class RenderUVMask(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionRenderUVMask",
            display_name="Render UV Mask",
            category=CATEGORY,
            search_aliases=["uv islands", "uv layout mask", "uv shells", "texture alpha", "unwrap mask"],
            description="Paints the UV islands of the mesh in white. Use it to make a texture transparent outside of them.",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Int.Input("resolution", default=0, min=0, max=8192, step=64, tooltip="0 = the size of the texture on the mesh, or "
                                                                                         "2048, like Bake Texture From Views."),
            ],
            outputs=[IO.Mask.Output(display_name="mask")],
        )

    @classmethod
    def execute(cls, mesh, resolution):
        if resolution == 0:
            resolution = 2048 if mesh.texture is None else max(mesh.texture.shape[1:3])
        islands = geometry.triangles(mesh, device(), uvs=True) * resolution
        return IO.NodeOutput((geometry.rasterize(islands, None, resolution, resolution)[0] >= 0).float().cpu()[None])


class CleanImageEdges(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ViewProjectionCleanImageEdges",
            display_name="Clean Image Edges",
            category=CATEGORY,
            search_aliases=["bleed edges", "extend colors", "edge padding", "remove halo", "defringe", "dilate colors"],
            description="Repaints the outline of the subject with the color from just inside it. Painted outlines mix with the "
                        "background, and that gray ends up on the mesh when the image is projected. Use it before Bake Texture From Views.",
            inputs=[
                IO.Image.Input("images"),
                IO.Mask.Input("mask", tooltip="The subject in white, like the mask of Render Wireframe or Render Mesh. One, or one per image."),
                IO.Int.Input("trim", default=3, min=0, max=256, tooltip="Pixels to replace inside the outline."),
                IO.Int.Input("bleed", default=12, min=0, max=1024, tooltip="Pixels to paint outside the outline."),
            ],
            outputs=[IO.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, images, mask, trim, bleed):
        return IO.NodeOutput(torch.stack([views.clean_edges(image[..., :3], subject, trim, bleed)
                                          for image, subject in zip(images, each_mask(mask, len(images)))]))


NODES = [LoadMeshWithBlender, LockViewerCamera, FitCameraToMesh, RenderWireframe, RenderUVMask, CleanImageEdges,
         SelectViews, MatchCamerasToImages, AlignImagesToMesh, MatchColorsBetweenViews]
