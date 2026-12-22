"""Finds Blender and runs blender_bridge.py with it. Only Load Mesh with Blender needs this."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import comfy.model_management
import folder_paths

SETTING = "ViewProjection.BlenderPath"  # registered in web/view_projection.js
HELP = ("Install it from https://www.blender.org/download/ or set the path to its executable in "
        "ComfyUI: Settings > View Projection > Blender path (or the BLENDER_PATH environment variable).")


def configured_path():
    """The path set by the user. It is a ComfyUI setting and not a node widget on purpose: a shared workflow should
    not carry somebody's folders, and it must not be able to choose which program runs on your PC."""
    settings = Path(folder_paths.get_user_directory()) / "default" / "comfy.settings.json"
    try:
        value = json.loads(settings.read_text(encoding="utf-8")).get(SETTING)
    except (OSError, ValueError):
        value = None
    return (value or os.environ.get("BLENDER_PATH") or "").strip().strip('"')


def find_blender():
    chosen = configured_path()
    if chosen:
        if Path(chosen).is_file():
            return chosen
        raise FileNotFoundError(f'Blender path not found: "{chosen}". {HELP}')
    if shutil.which("blender"):
        return shutil.which("blender")
    found = []
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(variable):
            root = Path(os.environ[variable])
            found += root.glob("Blender Foundation/Blender */blender.exe")
            found += root.glob("Steam/steamapps/common/Blender/blender.exe")
    found += [p for p in (Path("/Applications/Blender.app/Contents/MacOS/Blender"), Path("/snap/bin/blender")) if p.is_file()]
    if not found:
        raise FileNotFoundError(f"Blender was not found. {HELP}")
    # Newest version first ("Blender 4.5" > "Blender 4.2").
    return str(max(found, key=lambda p: [int(n) for n in re.findall(r"\d+", p.parent.name)]))


def run_blender(folder, **task):
    folder = Path(folder)
    task_file, log_file = folder / "task.json", folder / "blender.log"
    task_file.write_text(json.dumps(task), encoding="utf-8")
    command = [find_blender(), "--background", "--factory-startup", "--python-exit-code", "1",
               "--python", str(Path(__file__).with_name("blender_bridge.py")), "--", str(task_file)]
    with log_file.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            while process.poll() is None:
                comfy.model_management.throw_exception_if_processing_interrupted()  # lets Cancel stop Blender
                time.sleep(0.1)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
    if process.returncode:
        raise RuntimeError("Blender could not read the mesh:\n" + log_file.read_text(encoding="utf-8", errors="replace")[-2000:])
