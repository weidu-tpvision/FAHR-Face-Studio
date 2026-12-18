"""Stage the pinned Google GLR v4 Edge XXS model for offline Android builds."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "mobile/app/src/main/assets/gnm_edge_xxs.tflite"
CACHE = ROOT / ".gnm-cache/prediction/v4_0/landmarks/head/edge_xxs/model.tflite"
URL = "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite"
DIGEST = "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174"


def main():
    for path in (DEST, CACHE):
        if path.is_file():
            data = path.read_bytes()
            if sha256(data).hexdigest() == DIGEST:
                break
    else:
        with urlopen(URL, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != DIGEST:
            raise SystemExit("Unexpected Edge XXS checksum. Existing assets unchanged.")
    if not DEST.is_file() or sha256(DEST.read_bytes()).hexdigest() != DIGEST:
        DEST.write_bytes(data)
    print(f"Verified {DEST.name} ({len(data):,} bytes)")


if __name__ == "__main__":
    main()
