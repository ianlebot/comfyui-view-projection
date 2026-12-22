from comfy_api.latest import ComfyExtension

WEB_DIRECTORY = "./web"


class ViewProjectionExtension(ComfyExtension):
    async def get_node_list(self):
        from .nodes import NODES
        return NODES


async def comfy_entrypoint():
    return ViewProjectionExtension()
