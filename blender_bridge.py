"""Runs inside Blender, never inside ComfyUI. Reads the triangles, the UVs and the real polygon edges of a 3D file.

    blender --background --factory-startup --python blender_bridge.py -- task.json
"""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

task = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
source, kind = task["source"], Path(task["source"]).suffix.lower()
bpy.ops.wm.read_factory_settings(use_empty=True)
if kind == ".fbx":
    bpy.ops.import_scene.fbx(filepath=source)
elif kind in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=source)
elif kind == ".obj":
    bpy.ops.wm.obj_import(filepath=source)
else:
    raise ValueError("Supported formats: FBX, OBJ, GLB, GLTF.")

objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not objects:
    raise ValueError("The file has no mesh.")
has_uvs = all(o.data.uv_layers.active for o in objects)
vertices, uvs, edges = [], [], []
for obj in objects:
    mesh = obj.data
    mesh.calc_loop_triangles()
    points = [obj.matrix_world @ v.co for v in mesh.vertices]
    real = {tuple(sorted(e.vertices)) for e in mesh.edges}
    for triangle in mesh.loop_triangles:
        ids = list(triangle.vertices)
        vertices += [(points[i].x, points[i].z, -points[i].y) for i in ids]  # Blender is Z-up, ComfyUI is Y-up
        if has_uvs:
            corners = [mesh.uv_layers.active.data[loop].uv for loop in triangle.loops]
            uvs += [(uv.x, 1 - uv.y) for uv in corners]  # in ComfyUI v goes down
        # edges[k] is the edge opposite corner k. False for the diagonals added by the triangulation.
        edges.append([tuple(sorted((ids[(k + 1) % 3], ids[(k + 2) % 3]))) in real for k in range(3)])
np.savez(task["destination"], vertices=np.array(vertices, np.float32), uvs=np.array(uvs, np.float32), edges=np.array(edges, bool))
