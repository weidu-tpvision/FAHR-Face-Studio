# GEMINI.md — Developer & AI Agent Context Guide

This file documents the architecture, technical conventions, and operational details of **FAHR-Face Studio** for developers and AI coding agents.

---

## 1. Project Purpose

**FAHR-Face Studio** is an interactive web application and FastAPI server built around the **FAHR-Face** (*Foundation Artificial Intelligence for Health Recognition using Face Photographs*) models from AIM-Harvard (*The Lancet Digital Health*, 2026; Hugging Face: `fridolin22/FAHR-Face`).

It provides:
1. **Multi-face detection and 5-point eye-horizontal alignment** (`face_pipeline.py`).
2. **Biological age estimation (`FAHR-FaceAge` / `fahr_faceage.pth`)**, **Age Gap ($\Delta\text{Age}$)** calculation, and **12-layer $\times$ 12-head ViT Self-Attention Rollout** explainability (`model_service.py`).
3. **Foundation Model Masked Autoencoder (`FAHR-Face` / `fahr_face.pth`)** patch masking and pixel reconstruction (`model_service.py`).
4. **Desktop and mobile web** (`static/index.html` and `static/mobile.html`) served by FastAPI, plus **native Android** (`mobile/`, Kotlin and Jetpack Compose). All three expose Analyze, Explain, Reconstruct and 3D Studio.
5. **GNM 3D Studio** with 729 landmarks, head reconstruction from one to three photos, photo texture, attention overlays, expression controls and geometry export.

---

## 2. Architecture & Key Technical Decisions

### A. Dual Face Detection & Alignment Engine (`face_pipeline.py`)
- **OpenCV YuNet (Default)**: Uses OpenCV's lightweight **YuNet** 5-point landmark detector (`cv2.FaceDetectorYN` with `face_detection_yunet_2023mar.onnx`, 230 KB, auto-downloaded to `./checkpoints/`). Runs in ~10–25 ms without heavy dependencies, compatible with Python 3.10–3.14 and standalone Android ONNX Runtime.
- **RetinaFace (Upstream Reference)**: Pluggable support for `retina-face>=0.0.19` (powered by PyTorch/ONNX weights, downloading `retinaface.pth` ~118 MB on first use) to ensure 1:1 parity with the original AIM-Harvard benchmark scripts.
- **Eye-Horizontal Alignment (`align_and_crop_face`)**:
  - Computes the angle $\theta = \text{atan2}(\Delta y, \Delta x)$ between the subject's right and left eye landmarks.
  - Applies an affine rotation (`cv2.getRotationMatrix2D` + `cv2.warpAffine`) around the inter-ocular midpoint so the eyes are horizontal, then crops the transformed face bounding box.
  - Exposes `alignment_angle_deg`, `interocular_px`, `bbox`, `detector_backend`, and 5-point `landmarks` in the API response.

### B. `transformers 4.x` vs `5.x` Checkpoint Compatibility (`model_service.py`)
- The upstream checkpoints (`fahr_faceage.pth` and `fahr_face.pth`) were saved using `transformers 4.38.2`, where `ViTModel` layer keys are named:
  - `vit.encoder.layer.{i}.attention.attention.{query,key,value}.{weight,bias}`
  - `vit.encoder.layer.{i}.attention.output.dense.{weight,bias}`
  - `vit.encoder.layer.{i}.intermediate.dense.{weight,bias}`
  - `vit.encoder.layer.{i}.output.dense.{weight,bias}`
- In `transformers 5.x`, `ViTModel` renamed these submodules to `.layers.{i}.attention.{q,k,v,o}_proj` and `.layers.{i}.mlp.{fc1,fc2}`.
- `adapt_vit_state_dict()` in `model_service.py` automatically detects which naming convention the installed `transformers` version expects and remaps the keys 1-to-1 before calling `model.load_state_dict(state_dict, strict=True)`.

### C. Eager Attention for ViT Attention Rollout (`model_service.py`)
- `ViTConfig` is initialized with `attn_implementation="eager"` (`image_size=112, num_hidden_layers=12, num_attention_heads=12`).
- Without `attn_implementation="eager"`, newer versions of `transformers` default to `sdpa` (Scaled Dot-Product Attention), which returns `None` when `output_attentions=True` is requested.
- `compute_attention_rollout()` averages attention across the 12 heads at each layer, adds the identity matrix $I_{50}$ for residual connections ($0.5 A_l + 0.5 I$), row-normalizes, multiplies across all 12 layers, and extracts `rollout[0, 1:]` (the `CLS` token's attention to the $7\times 7 = 49$ image patches).

### D. Input Preprocessing Contract
- Both `FAHR-FaceAge` and `FAHR-Face MAE` strictly require:
  - Eye-aligned, tightly cropped RGB face image resized to **`112 × 112`** (`Image.Resampling.BILINEAR`).
  - Pixel values scaled to `[0, 1]` and normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

### E. Standalone On-Device Android AI Engine (`export_onnx.py` & `OnDeviceAiEngine.kt`)
- `export_onnx.py` wraps `ViTForAgeRegression` (including 12-layer Attention Rollout matrix multiplication), `ViTMAEForPreTraining` (including patch unpatchifying and MSE loss), and `RetinaFace` (ResNet50 backbone with baked-in 640×640 anchor decoding into 16,800 anchors × 15 values) into self-contained ONNX graphs (`opset=17`) and applies `UINT8` dynamic quantization:
  - `fahr_faceage_int8.onnx` = `82.4 MB`
  - `fahr_face_mae_int8.onnx` = `107.7 MB`
  - `retinaface_int8.onnx` = `28.7 MB`
  - `face_detection_yunet_2023mar.onnx` = `230 KB`
- On Android (`mobile/app/src/main/java/com/fahrface/mobile/OnDeviceAiEngine.kt`), the `.onnx` assets are stream-copied once to `context.filesDir` so `onnxruntime-android` can memory-map (`mmap`) them directly from flash storage without consuming JVM heap memory.
- `OnDeviceAiEngine.kt` executes on-device dual detectors: upstream **RetinaFace ResNet50** (default, identical to the Harvard research benchmark) and lightweight **YuNet**, performs eye-horizontal affine alignment via `android.graphics.Matrix`, runs `fahr_faceage_int8.onnx` and `fahr_face_mae_int8.onnx`, and renders the `224×224` Turbo colormap attention heatmap 100% offline on the Pixel 9.
- Changing the detector in **Settings** reruns analysis on the active portrait.

### F. GNM reconstruction and rendering

See the [project structure](README.md#project-structure) for the web and Android source files.

Each side slot accepts a file or a guided still. `static/gnm-camera.js` uses browser media streams and `SideCamera.kt` uses CameraX. Both show a mirrored guide with a three-second timer and review the unmirrored image. The angle cue is visual. Only **Use photo** replaces the side selection. Mobile browsers without live preview can request the native camera through a file input with `capture="user"`. Keep preview frames local and release the camera on capture, cancellation and backgrounding.

- **Input contract.** The selected face in Analyze supplies the front view. Either side slot can be filled independently. Changing the selected subject clears the side views. Each side photo must show one detectable face. The app does not verify identity. The front portrait supplies the initial expression and the only FAHR attention map.
- **Web API.** Both layouts use `static/gnm.js`. The client sends `POST /api/gnm/head` with front bounding box query parameters `x,y,w,h`, a multipart `file` and up to two repeated `sides` fields. The limit is 20 MB per file. `/api/gnm/landmarks` accepts only the front image. `gnm_api.py` runs one job at a time in a temporary directory, invokes the isolated worker and returns HTTP 409 when busy.
- **Web fitting.** `gnm_worker.py` uses YuNet for side views, fits equal-sized letterboxed frames, then maps cameras back into photo coordinates. The API defaults to `quality=fast` (Edge XXS). `quality=high` selects ViT Large landmarks with two crop refinements (1.59 GB on first use). `gnm_fit.py` initializes from the selected landmarks, ViT Large regression and PnP. Google's `FirstOrderFitter` uses `single_image_preset()` for one view and `same_person_preset()` for two or three. Identity is shared while pose and expression vary by photo.
- **Android fitting.** `HeadPhotos.kt` retains cropped side photos. `HeadReconstruction.kt` fits shared shape and per-view expressions with separate cameras. Fast uses 48 shape and 36 expression coefficients. High Quality reads the extra block of the 20 MB asset for 96 and 72 respectively. Both use Edge XXS. The phone needs no JAX runtime or web server.
- **Shared UV layout.** `gnm_uv.py` packs skin and outer-eye tiles with UVs per triangle corner. Web uses `gnm_texture.py` and Android uses `HeadAtlas.kt` to blend visible views into a 1024 × 1024 atlas in Fast. High Quality uses 2048 × 2048, matches side colors over visible skin, feathers edges and lights the textured surface. After changing the layout, regenerate Android assets with `setup_gnm_android.py` and check the binary reader and Gradle size check.
- **Viewer behavior.** Photo texture starts enabled. The web checkbox and Android chip switch to solid shading without refitting. Wireframe hides the texture temporarily. Keep the original mesh indices for attention, expression updates and geometry-only OBJ and GLB exports.

---

## 3. Development & Common Commands

Use `.venv` for FastAPI and `.venv-gnm` for the optional GNM worker and Android asset preparation. See [web setup](README.md#optional-web-setup) and [measured CPU timings](README.md#web-fitting-times). Set `FAHR_DISABLE_GNM=1` before starting FastAPI to disable GNM.

```powershell
# Run the FastAPI server
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000

# Pre-warm models into RAM and check status
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/status?warmup=true"

# Quick CLI smoke test on the sample portrait
.\.venv\Scripts\python.exe -c "from PIL import Image; from face_pipeline import detect_and_align_faces; from model_service import FAHRFaceService; img = Image.open('static/sample_face.jpg'); faces = detect_and_align_faces(img); svc = FAHRFaceService(); print(svc.predict_age_and_explain(faces[0]['aligned_pil'], 42)['predicted_age'])"
```

### GNM checks

```powershell
.\.venv\Scripts\python.exe -m unittest test_gnm
.\.venv-gnm\Scripts\python.exe -m unittest test_gnm_texture
node --test test_gnm_attention.mjs test_gnm_live.mjs test_face_age.mjs

# With Android assets prepared and a device or emulator connected
.\mobile\gradlew.bat -p mobile connectedDebugAndroidTest
```

For browser checks, visit `/` and `/mobile`. Build from the front alone, either side plus front, and all three views. Check replacement and removal, rotation, texture toggling, wireframe, attention, expressions and both exports. Synthetic angles test the pipeline. Use matching real portraits to assess texture seams.

### Updating the UI Screenshot (`docs/ui-screenshot.png`)
The frontend supports `?autorun=1`, which automatically loads `/static/sample_face.jpg`, sets chronological age to `42`, runs `/api/analyze`, and triggers `/api/mae` with `seed=42`. To regenerate `docs/ui-screenshot.png` after UI changes:
1. Ensure the server is running and warmed up (`GET /api/status?warmup=true`).
2. Run headless Chrome with `--window-size=1480,1280` and `--virtual-time-budget=15000` pointing to `http://127.0.0.1:8000/?autorun=1`.
