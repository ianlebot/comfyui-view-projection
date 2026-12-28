# View Projection for ComfyUI

Small nodes to paint a 3D model from images: render the wireframe from the view you like, let a model paint it, and get the images ready to project into the model's own UVs. One view, or all the way around.

![Concept, locked view, painted view and the result on the mesh](examples/capybara/overview.jpg)

I'm Ian, a game artist from Buenos Aires who went deep on AI. The first texture pass always felt the same to me: concept, model, concept, model, just to place the base colors. I wanted to start from paint instead of grey, so I built this.

It's a first pass, not the final art. You keep painting from there.

Each node does one thing and only uses ComfyUI's own types (`MESH`, `IMAGE`, `MASK` and cameras), so you can pull out the one you need and plug it into your own workflow.

## The nodes

You'll find them in **3d > view projection**.

| Node | What it does | In | Out |
|---|---|---|---|
| **Lock Viewer Camera** | Saves the view of a 3D viewer in the workflow, so moving the viewer doesn't change it | camera, model info | camera |
| **Fit Camera to Mesh** | Keeps the direction and frames the mesh, without perspective | mesh, cameras | cameras |
| **Render Wireframe** | Draws the mesh with its edges, one image per camera | mesh, cameras | images, mask |
| **Clean Image Edges** | Repaints the outline of the subject, so the background doesn't end up on the mesh | images, mask | images |
| **Render UV Mask** | Paints the UV islands in white | mesh | mask |
| **Select Views** | Takes a few images with their cameras, evenly spaced | images, cameras | images, cameras |
| **Match Cameras to Images** | Finds the angle each image really has, by its silhouette | mesh, images, cameras | images, cameras, mask, report |
| **Align Images to Mesh** | Moves each image the few pixels it needs to fall on the mesh | mesh, images, cameras | images |
| **Match Colors Between Views** | Evens out brightness and tint where the images show the same surface | mesh, images, cameras | images |
| **Load Mesh with Blender** | Opens FBX, and keeps quads as quads | 3D file | mesh |

Everything else is native: Load 3D, Get 3D Components, Create Camera Orbit, **Bake Texture From Views**, which does the projection into the UVs, and Apply Texture to Mesh. I had my own projection node. I compared both on the same views and ComfyUI's was as good or better, so mine is gone.

## What you need

- **ComfyUI.** Built on 0.48.1, on Windows. Older versions may miss some of the 3D nodes.
- **OpenCV,** only for Match Cameras to Images and Align Images to Mesh. It's the only extra Python package.
- **[Blender](https://www.blender.org/download/),** only for Load Mesh with Blender. You never have to open it. If it isn't found by itself, set the `BLENDER_PATH` environment variable to its executable and restart ComfyUI. Without Blender, use Get 3D Components: it reads OBJ and GLB, and the wireframe shows triangles.

### Install

With ComfyUI Manager, use **Install via Git URL** and paste `https://github.com/ianlebot/comfyui-view-projection`. Or by hand, from `ComfyUI/custom_nodes`:

```
git clone https://github.com/ianlebot/comfyui-view-projection
python -m pip install -r comfyui-view-projection/requirements.txt
```

Use ComfyUI's own Python for the second line (on the Windows portable version, `python_embeded\python.exe`). Then restart ComfyUI.

## Workflow 1: one view

**Templates > comfyui-view-projection > single_view**

You bring a concept and a mesh with UVs, and you lock the view that matches the concept. The workflow paints that view following your mesh and projects it into your UVs, as a transparent texture.

It uses these models:

| File | Folder in `ComfyUI/models` | Download |
|---|---|---|
| `qwen_image_edit_2511_bf16.safetensors` (40.9 GB) | `diffusion_models` | [Comfy-Org/Qwen-Image-Edit_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/tree/main/split_files/diffusion_models) |
| `qwen_2.5_vl_7b_fp8_scaled.safetensors` (9.4 GB) | `text_encoders` | [Comfy-Org/Qwen-Image_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/main/split_files/text_encoders) |
| `qwen_image_vae.safetensors` (0.25 GB) | `vae` | [Comfy-Org/Qwen-Image_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/main/split_files/vae) |
| `Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors` (0.85 GB) | `loras` | [lightx2v/Qwen-Image-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/main) |
| `RealESRGAN_x4plus.safetensors` (0.07 GB) | `upscale_models` | [Comfy-Org/Real-ESRGAN_repackaged](https://huggingface.co/Comfy-Org/Real-ESRGAN_repackaged/tree/main) |
| `handpainted_single_view_qwen_edit_2511.safetensors` (2.4 GB), the LoRA I trained | `loras` | [ianlebot/handpainted-single-view-qwen-edit-2511](https://huggingface.co/ianlebot/handpainted-single-view-qwen-edit-2511) |

1. Copy `examples/capybara/capybara.obj` to `ComfyUI/input/3d` and `examples/capybara/capybara_concept.png` to `ComfyUI/input`. The capybara is already set up, so you can just press Run.
2. For your own asset, load your concept and your mesh (FBX, OBJ, GLB or GLTF).
3. Turn the model in the viewer until it matches the concept, and press **Lock view**.
4. Press Run. Check the wireframe first, then the painted view. Don't like the painting? Change the seed.
5. Take the texture from `output/single_view` and put it as a layer over your base color. Lock another view and run again to add more layers.

On my RTX 3090 (24 GB) the capybara took 70 seconds, loading the models included, and 39 the next times. It fills the card, and in some of my runs the upscale step got stuck for minutes because of that. If it happens to you, start ComfyUI with `--reserve-vram 3`: I ran it three times that way without a problem. I haven't tried smaller cards with this version. The base model is big, so ComfyUI moves part of it to RAM.

What you should get is in [`examples/capybara/expected`](examples/capybara/expected).

## Workflow 2: all the way around

**Templates > comfyui-view-projection > turnaround_360**

My first idea for the other sides was to paint several views and stack them, and it came out like a patchwork: every view had its own light and its own cracks. What worked was painting only one view and letting a video model carry that look around the model. One video, one painting.

1. The locked view gets painted, like in the first workflow.
2. Two Create Camera Orbit nodes make the turn, and Render Wireframe draws it.
3. A video model repaints that turn, starting from your painted view. The example uses MiniMax H3.
4. Select Views, Match Cameras to Images, Align Images to Mesh and Match Colors Between Views get 8 good views out of the video.
5. Bake Texture From Views puts them together in your UVs.

**The nodes work with any video model.** They only need its frames, so anything that follows a control video and a first frame can take the place of H3.

**Before you use H3, read [its license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).** It leaves out the European Union, the United Kingdom, South Korea and the United States, for the model and for what it makes. There's a summary in [LICENSES.md](LICENSES.md).

H3 files, all from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3): `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (21.0 GB, `diffusion_models`), `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (15.7 GB, `text_encoders`), `minimax_h3_video_vae_int8_convrot.safetensors` (2.8 GB, `vae`) and `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` (2.0 GB, `loras`).

On the same RTX 3090 the whole thing took 13 minutes, loading the models included. About 9 of them are the video.

### Why the frames need matching

This was the hardest part. The video never follows the turn perfectly: it runs a little faster, or starts a little late. If you project it as it comes, the paint lands in the wrong place.

I test it without any model. The capybara is painted with known colors and the video is made wrong on purpose: up to 10.6 degrees off, a bit low, a bit small, and with a different brightness in each view.

| | Average color error, out of 255 |
|---|---|
| As it comes | 12.1 |
| + Match Cameras to Images | 4.2 |
| + Align Images to Mesh | 3.5 |
| + Match Colors Between Views | 1.2 |
| A perfect video | 0.1 |

The angles came back with an average error of 0.7 degrees, 1.1 at worst. That measures the geometry, not how good a video model paints.

## What it can't do

- **It only paints what a view sees.** A hand in front of a face leaves a hole on the face: split the model, or paint that part yourself. The `confidence` output of Bake Texture From Views shows what was seen.
- **It doesn't fix a mesh that doesn't match the concept.** The mesh wins over the sketch, so if they don't agree, you'll see it.
- **Surfaces that turn away from the view look stretched.** Lock another view for them.
- **The turn goes around once, at the height you locked.** The top and the bottom may never be seen. They get the colors around them.
- **Round things are hard to match.** The angle comes from the silhouette, and a barrel looks the same from every side.
- **One 0-1 UV tile only.** No UDIMs. Overlapping or mirrored UVs share the same pixels.
- **Base color only.** No normal, roughness or alpha maps.
- **Simple assets and props work best.** Hair over a face or loose cloth hide too much.

## Use one node on its own

- **A control video of any mesh:** Get 3D Components + Create Camera Orbit + Render Wireframe.
- **The real camera of a render or a painting:** Match Cameras to Images. Give it your own mask if you have one; without it, the node finds the subject by itself and gives you that mask back.
- **Less grey on the borders of a bake:** Clean Image Edges, before Bake Texture From Views.
- **A transparent texture from any bake:** Render UV Mask + Join Image with Alpha.

Every input has a tooltip, and the info panel of each node lists them all.

## For your own nodes

- Cameras are the native `camera_info`, one or a list. Perspective and rectangular images work too.
- `MESH` has no quads, so Load Mesh with Blender adds one extra to it, `mesh.polygon_edges`. Nodes that don't know it ignore it, and Render Wireframe draws every triangle when it's missing.
- `geometry.py` and `views.py` don't import ComfyUI. `python tests/test_views.py` checks them on the CPU.
- `tests/*_api.json` are the two workflows in API format.

## Credits

- [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) by the Qwen team and [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) by MiniMax, repackaged by Comfy Org.
- [Qwen-Image-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Lightning) by lightx2v.
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang and contributors.
- [Blender](https://www.blender.org), [OpenCV](https://opencv.org) and [ComfyUI](https://github.com/Comfy-Org/ComfyUI).

I designed it, trained the LoRA and tested it. The code was written with AI coding agents. The LoRA is trained on my own set of 55 images: models generated with [Tripo](https://www.tripo3d.ai), most of them edited by hand in 3DCoat. The capybara mesh comes from Tripo too.

This is a personal project. The code is [GPL-3.0](LICENSE) and the LoRA is Apache 2.0. For the models and the example files, see [LICENSES.md](LICENSES.md).

If you paint textures, I'd love to know what you'd change!
