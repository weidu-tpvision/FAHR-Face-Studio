"""Install optional browser-only face tracking assets beside the desktop UI."""
import hashlib
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
VIEWER = ROOT / ".gnm-viewer"
ASSETS = ROOT / "static" / "gnm-live-assets"
MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
VERSION = "0.10.22-rc.20250304"


def install():
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm:
        raise SystemExit("Install Node.js with npm first.")
    subprocess.run([npm, "install", "--prefix", str(VIEWER), "--ignore-scripts",
                    "--save-exact", "--no-audit", "--no-fund",
                    f"@mediapipe/tasks-vision@{VERSION}"], check=True)
    package = VIEWER / "node_modules/@mediapipe/tasks-vision"
    cache = VIEWER / "face_landmarker.task"
    if not cache.exists() or hashlib.sha256(cache.read_bytes()).hexdigest() != SHA256:
        with urlopen(MODEL, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise SystemExit("Unexpected face tracker checksum.")
        cache.write_bytes(data)
    ASSETS.mkdir(exist_ok=True)
    shutil.copytree(package / "wasm", ASSETS / "wasm", dirs_exist_ok=True)
    shutil.copyfile(package / "vision_bundle.mjs", ASSETS / "vision.js")
    shutil.copyfile(cache, ASSETS / cache.name)
    print("Live face tracking assets ready.")


if __name__ == "__main__":
    install()
