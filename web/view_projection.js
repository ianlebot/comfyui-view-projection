// The Lock view / Unlock buttons of Lock Viewer Camera, and the Blender path as a ComfyUI setting.
import { app } from "../../scripts/app.js";

const VIEW_WIDGETS = ["viewport_state", "image"]; // where the 3D viewers keep their camera

// The viewer connected to this node, directly or through reroutes.
function findViewer(node) {
  const slot = node.inputs.findIndex((input) => input.name === "camera_info");
  let source = slot < 0 ? null : node.getInputNode(slot);
  while (source && source.inputs?.length === 1 && !source.widgets?.length) source = source.getInputNode(0);
  return source;
}

async function readView(viewer) {
  const index = viewer?.widgets?.findIndex((w) => VIEW_WIDGETS.includes(w.name) && w.serializeValue) ?? -1;
  const state = index < 0 ? null : await viewer.widgets[index].serializeValue(viewer, index);
  return state?.camera_info ? { camera_info: state.camera_info, model_3d_info: state.model_3d_info ?? [] } : null;
}

app.registerExtension({
  name: "view_projection.lock_viewer_camera",
  settings: [
    {
      id: "ViewProjection.BlenderPath",
      category: ["View Projection", "Blender", "Path"],
      name: "Blender path",
      tooltip: "Full path to the Blender executable. Leave it empty to find it automatically.",
      type: "text",
      defaultValue: "",
    },
  ],
  nodeCreated(node) {
    if (node.comfyClass !== "ViewProjectionLockViewerCamera") return;
    const toast = (severity, detail) => app.extensionManager.toast.add({ severity, summary: "Lock Viewer Camera", detail, life: 4000 });
    const saved = node.widgets.find((w) => w.name === "saved_view");
    const save = (value) => {
      saved.value = value;
      saved.callback?.(value);
      node.setDirtyCanvas(true, true);
    };
    node.addWidget("button", "Lock view", null, async () => {
      const view = await readView(findViewer(node));
      if (!view) return toast("warn", "Connect camera_info from a Load 3D node and load a mesh in it first.");
      save(JSON.stringify(view));
      toast("success", "View locked. Moving the viewer won't change it.");
    }, { serialize: false });
    node.addWidget("button", "Unlock", null, () => {
      save("");
      toast("info", "Unlocked. It follows the viewer again.");
    }, { serialize: false });
  },
});
