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
          x: int, y: int, w: int, h: int):
    if not status()[mode]:
        raise HTTPException(503, "Optional GNM dependencies unavailable. See README.")
    if w <= 0 or h <= 0:
        raise HTTPException(422, "Invalid face dimensions.")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Another GNM job is running. Please retry when it finishes.")
    try:
        with tempfile.TemporaryDirectory() as work:
            source, output = Path(work) / "photo", Path(work) / "result"
            payload = file.file.read(MAX_UPLOAD_BYTES + 1)
            if len(payload) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Uploaded image exceeds 20 MB limit.")
            source.write_bytes(payload)
            env = dict(os.environ, GNM_CACHE_DIR=str(ROOT / ".gnm-cache"))
            job = subprocess.run(
                [str(PYTHON), str(ROOT / "gnm_worker.py"), mode, str(source),
                 str(output), json.dumps([x, y, w, h])],
                env=env, stderr=subprocess.PIPE, timeout=1800,
            )
            if job.returncode:
                logging.error("GNM failed: %s", job.stderr.decode(errors="replace")[-3000:])
                raise HTTPException(502, "GNM failed. Check model downloads and server logs.")
            return Response(output.read_bytes(), media_type="application/json")
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "GNM timed out. Check the model download and retry.")
    finally:
        busy.release()
