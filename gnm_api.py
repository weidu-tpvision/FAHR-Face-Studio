"""Optional desktop inference. No GNM packages imported by the FAHR server."""
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from typing import Literal

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv-gnm" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
THREE = ROOT / ".gnm-viewer/node_modules/three"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
router = APIRouter(prefix="/api/gnm")
busy = threading.Lock()


@router.get("/status")
def status():
    enabled = os.getenv("FAHR_DISABLE_GNM") != "1" and PYTHON.is_file()
    return {"landmarks": enabled, "head": enabled and all(
        (THREE / "build" / f"three.{part}.min.js").is_file() for part in ("module", "core")
    )}


@router.get("/viewer/{asset}")
def viewer(asset: Literal["three.module.min.js", "three.core.min.js",
                          "OBJExporter.js", "GLTFExporter.js"]):
    if not status()["head"]:
        raise HTTPException(404)
    folder = "examples/jsm/exporters" if asset.endswith("Exporter.js") else "build"
    return FileResponse(THREE / folder / asset, media_type="text/javascript")


@router.post("/{mode}")
def infer(mode: Literal["landmarks", "head"], file: UploadFile,
          x: int, y: int, w: int, h: int, sides: list[UploadFile] | None = None,
          quality: Literal["fast", "high"] = "fast"):
    if not status()[mode]:
        raise HTTPException(503, "Optional GNM dependencies unavailable. See README.")
    if w <= 0 or h <= 0:
        raise HTTPException(422, "Invalid face dimensions.")
    if sides and (mode != "head" or len(sides) > 2):
        raise HTTPException(422, "Only 3D heads accept up to two side photos.")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Another GNM job is running. Please retry when it finishes.")
    try:
        with tempfile.TemporaryDirectory() as work:
            source, output = Path(work) / "photo", Path(work) / "result"
            extra = []
            for i, upload in enumerate([file, *(sides or [])]):
                path = source if i == 0 else Path(work) / f"side{i}"
                payload = upload.file.read(MAX_UPLOAD_BYTES + 1)
                if len(payload) > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Each photo must be 20 MB or smaller.")
                path.write_bytes(payload)
                if i:
                    extra.append(str(path))
            env = dict(os.environ, GNM_CACHE_DIR=str(ROOT / ".gnm-cache"), GNM_QUALITY=quality)
            job = subprocess.run(
                [str(PYTHON), str(ROOT / "gnm_worker.py"), mode, str(source),
                 str(output), json.dumps([x, y, w, h]), *extra],
                env=env, stderr=subprocess.PIPE, timeout=1800,
            )
            if job.returncode == 2 and output.is_file():
                raise HTTPException(422, output.read_text())
            if job.returncode:
                logging.error("GNM failed: %s", job.stderr.decode(errors="replace")[-3000:])
                if quality == "high":
                    raise HTTPException(502, "High Quality failed. Check the ViT Large download and server RAM, or select Fast.")
                raise HTTPException(502, "GNM failed. Check model downloads and server logs.")
            return Response(output.read_bytes(), media_type="application/json",
                            headers={"Cache-Control": "no-store"})
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "GNM timed out. Check the model download and retry.")
    finally:
        busy.release()
