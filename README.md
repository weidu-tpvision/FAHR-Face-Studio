# FAHR-Face Studio

**Interactive Biological FaceAge, Explainable ViT Attention Rollout & Masked Autoencoder (MAE) Foundation Model Explorer**

Built on top of [**FAHR-Face**](https://github.com/AIM-Harvard/FAHR-Face) (*Foundation Artificial Intelligence for Health Recognition using Face Photographs*), developed by the **Artificial Intelligence in Medicine (AIM) Program** at Mass General Brigham and Harvard Medical School (*The Lancet Digital Health*, 2026).

## Screenshots

The same sample portrait appears in all three interfaces. Desktop and mobile web send photos to the FastAPI server. The native Android app processes them offline on the device.

### Desktop web

![Desktop Analyze shows five facial landmarks and compares a FaceAge estimate of 41 with the sample age of 42](docs/desktop-analyze.jpg)

<details>
<summary>View Explain, Reconstruct and 3D Studio on desktop</summary>

#### Explain

![Attention heatmap over the aligned face with a breakdown by facial region](docs/desktop-explain.jpg)

#### Reconstruct

![Original portrait, masked input, reconstructed image and raw prediction at 75% masking](docs/desktop-reconstruct.jpg)

#### 3D Studio

![Sample portrait beside a rotated 3D head and the expression controls](docs/desktop-head.jpg)

</details>

Choose **Upload photo**, **Camera** or **Try sample portrait** to start analysis. Switch between **Analyze**, **Explain**, **Reconstruct** and **3D Studio** to explore the selected face. For group photos, select a face in the portrait or the sidebar. Each face has its own optional actual age in **Analyze**. **Export JSON** includes every face and leaves missing ages and differences blank (`null`).

Use **Settings** for the detector, pre-aligned images, model status and the mobile web view. Reanalyzing creates a fresh set of detections and clears entered ages. The sample starts with an illustrative age of 42.

### Mobile web

Open [`/mobile`](http://127.0.0.1:8000/mobile) on the server computer or use the server’s LAN address on your phone. Tap **Sample** to try the four workspaces shown here at Pixel 9 screen dimensions.

| Analyze | Explain | Reconstruct | 3D Studio |
| :---: | :---: | :---: | :---: |
| ![Mobile web portrait with the age difference gauge](docs/mobile-web-analyze.jpg) | ![Mobile web heatmap and regional attention bars](docs/mobile-web-explain.jpg) | ![Mobile web reconstruction grid and mask ratio slider](docs/mobile-web-reconstruct.jpg) | ![Mobile web overlay of 729 landmarks on the sample portrait](docs/mobile-web-mesh.jpg) |

### Native Android

The Pixel 9 emulator shows the same four workspaces running offline.

| Analyze | Explain | Reconstruct | 3D Studio |
| :---: | :---: | :---: | :---: |
| ![Android portrait analysis and age comparison](docs/mobile-pixel9-ui.png) | ![Android attention map and regional distribution](docs/pixel9-explain.png) | ![Android reconstruction with the random mask control](docs/pixel9-reconstruct.png) | ![Android face mesh on the sample portrait](docs/pixel9-gnm.png) |

The native Kotlin and Jetpack Compose app in `./mobile` runs offline. Use **Analyze** to choose a photo, take a selfie or compare each face with an optional age. **Explain** shows attention over the aligned portrait. **Reconstruct** compares the original, masked input, composite and raw prediction. **3D Studio** includes landmarks, a rotatable head, expressions and live animation.

The sample opens automatically. Use **Settings** to switch between RetinaFace and YuNet. Changing detectors runs a fresh analysis. The expand button hides the app header and navigation. Tap restore or use Android Back to return.

---

## Overview

**FAHR-Face** is a Vision Transformer (ViT) Masked Autoencoder foundation model pre-trained on **over 40 million** facial images (WebFace42M) by masking 75% of image patches and reconstructing raw pixels. Its downstream model, **FAHR-FaceAge**, was fine-tuned across **743,152** age-labeled photographs from 10 public datasets (achieving a 5.1-year Mean Absolute Error on the APPA-REAL benchmark) to estimate biological/apparent facial age. Clinical validation across >43,000 patients demonstrated that the **Age Gap ($\Delta\text{Age} = \text{Predicted FaceAge} - \text{Chronological Age}$)** serves as a non-invasive biomarker correlated with physiological aging and frailty.

While the upstream research repository provides batch CLI scripts requiring a legacy Python 3.8 + TensorFlow (`retina-face`) setup, **FAHR-Face Studio** packages the models into a modern, zero-TensorFlow, full-stack web application and REST API that runs out-of-the-box on modern Python (3.10–3.14) and PyTorch (CPU or CUDA GPU).

---

## Key Features

- **1-Click Sample Demo, Photo Upload & Live Webcam Capture**
  - Test immediately with the built-in synthetic studio portrait (**"Try Sample Portrait"**), drag-and-drop any portrait or group photo, or capture a frame live from your webcam.
  - Automatic EXIF orientation correction for smartphone portraits.
- **Dual 5-Point Landmark Detection & Eye-Horizontal Alignment (YuNet & RetinaFace)**
  - **OpenCV YuNet (Default, Fast & Lightweight)**: OpenCV's 230 KB **YuNet** detector (`cv2.FaceDetectorYN`), running in ~10–25 ms without heavy dependencies.
  - **RetinaFace (Upstream Reference)**: Pluggable support for the exact upstream **RetinaFace** architecture (`retina-face>=0.0.19` powered by PyTorch/ONNX weights), ensuring 1:1 fidelity with the original Harvard publication.
  - Automatically detects single or multiple faces in an image, computes the inter-ocular tilt angle ($\theta^\circ$), rotates the face around the eye midpoint so the eyes are horizontal (`align=True`), and crops to the `112×112` RGB resolution required by FAHR-Face.
  - Easily toggle between **YuNet** and **RetinaFace** from the web UI dropdown or API parameter.
- **Biological FaceAge & Age Gap ($\Delta\text{Age}$) Calculator**
  - Runs [`ViTForAgeRegression`](ViTForAgeEstimation.py) (`fahr_faceage.pth`) in **~40–60 ms on CPU** (even faster on GPU).
  - Dynamically computes $\Delta\text{Age} = \text{Predicted FaceAge} - \text{Chronological Age}$ with an interactive visual biomarker scale.
- **Explainable AI — 12-Layer × 12-Head ViT Attention Rollout**
  - Extracts self-attention maps across all 12 Vision Transformer layers and 12 heads, computing **Attention Rollout** from the `CLS` regression token to the $7\times 7$ grid of $16\times 16$ facial patches.
  - Interactive heatmap opacity slider, $7\times 7$ patch grid overlay toggle, and anatomical zone attribution bars (*Forehead & Glabella*, *Periorbital & Eyes*, *Cheeks & Nasolabial*, *Mouth, Chin & Jaw*).
- **FAHR-Face Foundation Model — Masked Autoencoder (MAE) Reconstruction**
  - Interactive explorer for `fahr_face.pth` (`ViTMAEForPreTraining`).
  - Mask 25%–90% of facial patches (default **75% = 37 of 49 patches masked**) and inspect how the foundation model reconstructs missing facial features from sparse visible context.
- **Structured JSON Export & REST API**
  - Export complete per-face biomarker telemetry (`bbox`, `alignment_angle_deg`, `interocular_px`, 5-point landmarks, `predicted_age`, `age_gap`, `regional_attribution`, and the $7\times 7$ attention matrix) as JSON.

---

## 3D Studio on web and Android

Start with a front portrait in **Analyze**. Open **3D Studio** and use **Photos · 1** to add either side or both. On Android, open **3D Head** first. For the best match, keep the same expression and lighting across all views.

1. Under **Left view** or **Right view**, select **Choose photo** for an existing picture or **Take photo** for guided capture.
2. In the mirrored preview, center your face in the oval. Tap **Capture in 3s**, turn 30–45° toward the arrow and hold still. Keep both eyes visible. The guide shows the intended direction and angle. It does not measure your pose.
3. Review the unmirrored frame and select **Retake**, **Use photo** or **Cancel**. Cancel keeps the previous photo. Repeat for the other side if desired.
4. On web, select **Build 3D Head** to send the selected images to the server. On Android, tap **Use 2 photos** or **Use 3 photos** to fit offline.

The browser needs HTTPS or localhost for a live preview. If you connect from your phone over local HTTP, **Open camera** requests the phone’s camera app after showing the turn instructions. The phone controls its own preview and shutter. If camera access is unavailable, use **Choose photo**.

| Platform | Where the head is fitted | How to see the solid mesh |
|---|---|---|
| Desktop and mobile web | FastAPI server using Google's JAX `FirstOrderFitter` | Uncheck **Photo texture** beside **Wireframe**. |
| Native Android | Offline on the phone using a compact Kotlin fitter and bundled GNM assets | Tap the **Photo texture** chip below the viewer. |

Photo texture starts enabled. Turning it off keeps the fitted shape, including contributions from side views, and preserves your expression edits. You can switch back without rebuilding. Wireframe temporarily hides the texture. OBJ and GLB exports always omit the texture.

### Reconstruction quality

**Fast** is the default for one, two or three photos. Switching presets keeps the photos. On desktop and mobile web, choose a preset and select **Build 3D Head** again. On Android, open **3D Head** and tap the preset to refit automatically.

| Preset | Desktop and mobile web | Android | Photo texture |
|---|---|---|---|
| Fast | Edge XXS landmarks (33 MB) | 48 shape and 36 expression coefficients | 1024 × 1024 |
| High Quality | ViT Large landmarks with two crop refinements (1.59 GB server download on first use) | 96 shape and 72 expression coefficients | 2048 × 2048 |

High Quality takes more time and memory. It adjusts side photo colors using overlapping skin, softens texture edges and adds lighting that follows the surface as you rotate the head. Detail still depends on the source photos. Android keeps Edge XXS for both presets and works offline. Live landmark tracking is unchanged.

### Fast web fitting times

These are individual measurements from clicking **Build 3D Head** to seeing the result in Chrome. The server ran on an Intel Core Ultra 7 265H CPU with the models already downloaded.

| Photos | Test input | Elapsed time |
|---|---|---:|
| 1 | Sample portrait | 83 s |
| 2 | Sample portrait repeated to test the second slot | 144 s |
| 3 | Sample portrait and two rendered side views | 117 s |

Each configuration ran once with different inputs. Allow a few minutes per build. These runs do not establish how speed scales with photo count or how well real side photos will align.

### Optional web setup

Desktop and mobile web can run [Google GNM Prediction](https://github.com/google/GNM/tree/main/gnm/prediction)
on the selected face. The base desktop app works without GNM. The native Android build also uses this Python environment to prepare its bundled assets.
With Git, uv and npm installed, run these once from the repository root in PowerShell.

```powershell
uv venv --python 3.12 .venv-gnm
uv pip install --python .venv-gnm "google-gnm[predict] @ git+https://github.com/google/GNM.git@d8cc2ed9b21cec0f13e88852df44cf84e0f7e0b7" pillow
npm.cmd install --prefix .gnm-viewer --ignore-scripts --no-audit --no-fund three@0.180.0
```

Keep running FastAPI from the original environment. Choose **Try sample portrait**
on desktop or **Sample** on mobile web, then open **3D Studio**.

- **Face Mesh** uses the selected landmark model. Adjust point
  opacity to compare all 729 predicted positions with the photo.
- **Photos · 1** uses the selected portrait as the front view. Optionally add
  either side or both before building. Use one person per side photo, the same
  expression and lighting, and turns of about 30–45°. The app does not check
  identity. Use **Remove** to clear a side view. Changing the selected
  face clears both slots.
- **Build 3D Head** uses Google's JAX `FirstOrderFitter` with
  `single_image_preset()` for one photo or `same_person_preset()` for two or
  three. The latter fits one identity with separate poses and expressions.
  Initialization uses the selected landmarks, the 1.9 GB ViT Large regressor,
  GNM Head v4 and PnP alignment. Allow several GB of server RAM and disk
  space. Fitting can take several minutes per request.
- **Photo texture** blends visible skin and eye regions in Google's UV layout.
  More direct views get more weight. Hidden areas keep solid shading. Hair,
  glasses, shadows or mismatched expressions can cause artifacts. Drag to
  rotate, scroll or pinch to zoom, or toggle wireframe in a WebGL 2 browser.
- **Expression Lab** appears after reconstruction. Adjust Smile, Surprise,
  Pucker, Frown, Left wink and Right wink. Each slider blends the original
  mesh toward a full-face target generated by Google's bundled semantic
  sampler. Targets use the same predicted identity and pose. Weights above
  100% combined are normalized. **Restore original** clears all six sliders.
  **Reset view** only resets rotation and zoom.
- **Export OBJ** or **Export GLB** saves the current expression as a static
  mesh with normals, centered and Y-up in model units (metres). Use metres
  when importing unitless OBJ files. Viewer zoom, rotation and wireframe
  have no effect on the file. Neither format includes the photo, textures,
  a rig or editable expression targets.

The browser sends the full-resolution JPEG returned by analysis and the selected
face box to the local server. Building a head also sends any selected side
photos (JPEG, PNG or WebP, up to 20 MB each). The worker processes one request at a time,
removes temporary inputs and outputs on completion, and caches model files in
`.gnm-cache/`. Model startup repeats per request to release memory between runs.
If a download fails, check server logs and retry. To hide the panel and disable
both endpoints, set `$env:FAHR_DISABLE_GNM='1'` before starting FastAPI.
Run `python -m unittest test_gnm` in the base environment for offline checks.
Run `python -m unittest test_gnm_texture` in the GNM environment to check UV
rasterization, occlusion and blending with one, two and three synthetic views.

<details>
<summary>Desktop fit and mobile web photo controls</summary>

The desktop example uses the sample portrait and two synthetic side views rendered from its first fit. The mobile example shows the picker with the sample loaded into the right slot.

![Desktop three-view fit with photo texture enabled](docs/web-gnm-three-views.png)

<img src="docs/mobile-web-gnm-picker.png" alt="Mobile web picker with a right photo selected" width="320" />
</details>

### 3D FAHR attention

After **Build 3D Head**, enable **3D FAHR attention** and adjust **Opacity**.
Compare the colored mesh with the 2D attention panel. Warm colors indicate
higher relative attention within the front portrait. Side views do not contribute to the heatmap.
The map uses the original 7×7 ViT attention rollout, interpolated for display.
It cannot establish which features caused an age estimate.

GNM uses estimated camera intrinsics to project the original mesh into the
photo. The `image_to_crop` affine transform from `/api/analyze` maps photo
pixel centers to normalized FAHR crop coordinates. The viewer samples the
same Turbo heatmap as the 2D panel, excluding out-of-crop and occluded vertices.
Alignment is approximate, particularly around silhouettes and for large head
turns. The colors remain attached during expressions and webcam animation.
FAHR runs only on the analyzed photo. OBJ and GLB exports omit the overlay.

Run `node --test test_gnm_attention.mjs test_gnm_live.mjs` to check visibility,
projection and expression mapping.

### Live webcam animation (optional desktop add-on)

After installing the GNM viewer, run `python setup_gnm_live.py` from the
repository root. This installs MediaPipe Tasks Vision in the optional viewer
directory, verifies the downloaded Face Landmarker model by SHA-256, and
stages the browser files under `static/gnm-live-assets/`. These files stay
out of Git. The rest of the app works without this step.

1. Open the desktop page on localhost or HTTPS. Refresh if it was already open.
2. Analyze a portrait and select **Build 3D Head**. The portrait supplies the
   head geometry. The person using the camera can be different.
3. Face the camera, click **Start live animation**, and allow video access.
   The first tracked pose sets the center. Use **Recenter pose** to change it.
4. Turn or tilt your head, smile, wink, or pucker. The mirrored preview and
   tracking rate appear beside the viewer. Exports capture a single expression.
5. **Stop live animation** restores manual expression settings and rotation.
   Changing faces, starting another analysis, hiding the page or switching to
   **Use Webcam** also stops the animation.

Live mode uses one face, smooths pose and maps browser-side MediaPipe scores
to the six GNM expression targets. These are approximate whole-face blends,
so simultaneous movements can be less pronounced. The app does not record,
upload or request audio for live animation. The separate **Capture & Analyze
Frame** action sends a still image to the FAHR server as before.

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Input Photo / Webcam\n(EXIF Transposed)"] --> B["YuNet 5-Landmark Detection\n& Eye-Horizontal Affine Alignment"]
    B --> C["112×112 RGB Crop\n+ ImageNet Normalization"]
    C --> D["FAHR-FaceAge\n(fahr_faceage.pth)"]
    C --> E["FAHR-Face MAE\n(fahr_face.pth)"]
    D --> F["Predicted FaceAge & ΔAge\n+ 12L×12H ViT Attention Rollout"]
    E --> G["75% Masked Patch Inpainting\n& Pixel MSE Loss"]
```

### How the Underlying FAHR-Face Foundation Model Works & Alignment Requirements

Based on the upstream [`AIM-Harvard/FAHR-Face`](https://github.com/AIM-Harvard/FAHR-Face) source code and the published study (*The Lancet Digital Health*, 2026 / [`arXiv:2506.14909`](https://arxiv.org/abs/2506.14909)):

#### 1. Image Processing & ViT-MAE Architecture
- **Adapted from `facebook/vit-mae-base` to `112 × 112` Resolution:** Rather than training from random initialization, FAHR-Face initialized from Meta AI's `facebook/vit-mae-base` (`224×224`, $14\times 14 = 196$ patches) and bicubically interpolated the encoder and decoder 2D positional embeddings down to a **`7 × 7` grid of 49 non-overlapping `16 × 16` pixel patches** (`112 × 112` RGB input + 1 `[CLS]` token = 50 sequence tokens).
- **Self-Supervised Pre-training on WebFace42M:** Pre-trained for 23 epochs (`batch_size=1024`) on **40,615,808** facial photographs (~2 million identities) from WebFace42M. During pre-training, **75% of the patches (37 of 49)** are randomly masked; the 12-layer ViT encoder processes only the visible patches while the decoder reconstructs the missing raw pixels.
- **Downstream Fine-Tuning (`FAHR-FaceAge`):** The MAE decoder is discarded, and a linear regression head maps the 768-dimensional `[CLS]` token embedding from the 12-layer encoder to a continuous biological age prediction (trained with L1/MAE loss across 743,152 images in a two-stage oversampled + age-balanced curriculum).

#### 2. Face Alignment & Pose Requirements (2D Roll Tilt vs. 3D Frontal Yaw)

A key distinction exists between **2D in-plane head tilt (roll)** and **3D out-of-plane viewing angle (yaw)**:

| Property | Requirement | Upstream Code & Paper Evidence |
| :--- | :--- | :--- |
| **Input Resolution & Normalization** | **`112 × 112` RGB**, ImageNet mean/std | `ViTConfig(image_size=112)` with `patch_size=16` ($7\times 7$ patch grid) and `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`. |
| **2D Vertical / Eye-Horizontal Alignment (No Tilt / Roll)** | **Required** prior to model inference | Because ViTs rely on fixed learned positional embeddings for each of the $7\times 7$ patches, the network expects upright, eye-level faces. All 40.6M WebFace42M pre-training images and downstream training/clinical cohorts were pre-aligned with `RetinaFace.extract_faces(..., align=True)` (`other/face_crop_align.py`, `run.py`, Paper pp. 22–23, 27), which rotates the image in 2D so the inter-ocular line is horizontal ($\Delta y = 0$). **FAHR-Face Studio** performs this eye-horizontal affine alignment automatically (`face_pipeline.py`) so users can upload tilted photos without manual cropping. |
| **Residual Tilt Tolerance** | **$\pm 10^\circ$** (`FaceAge`) / **$\pm 5^\circ$** (`FaceSurvival`) | To prevent sensitivity to minor landmark jitter after alignment, downstream supervised training added `transforms.RandomRotation(degrees=10)` (`train_fahr_faceage/loader.py`, Paper p. 23) along with `RandomResizedCrop(scale=(0.8, 1.0))` and `RandomHorizontalFlip(p=0.5)`. |
| **3D Frontal Pose (Yaw / Viewing Angle)** | **Not strictly required** (robust to moderate yaw, e.g., $\pm 22.5^\circ$) | WebFace42M pre-training spans full yaw angles from $-90^\circ$ to $+90^\circ$ (Paper Supplement p. 22). In paired robustness evaluations on the **FEI Face Database** ($n=200$ pairs at $22.5^\circ$ left/right yaw vs. frontal), `FAHR-FaceAge` showed no statistically significant difference ($P > 0.05$, mean difference $0.25\text{--}0.55$ years, Paper pp. 5, 26, 34). *(Note: Only the paper's population-level 3D canonical MediaPipe mesh projection on p. 28 assumes a frontal camera perspective).* |

---

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/weidu-tpvision/FAHR-Face-Studio.git
cd FAHR-Face-Studio
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

*(Note: Model checkpoints `fahr_faceage.pth` and `fahr_face.pth` from [`fridolin22/FAHR-Face`](https://huggingface.co/fridolin22/FAHR-Face) and the 230 KB OpenCV YuNet detector are downloaded automatically into `./checkpoints/` on first run — no Hugging Face login or manual download required).*

### 3. Run the Application

```powershell
# Windows (bind 0.0.0.0 so your Pixel 9 or LAN devices can also connect)
.\.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000

# macOS / Linux
./.venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

- **Desktop Studio UI:** Open **`http://127.0.0.1:8000`** in your browser.
- **Pixel 9 Mobile Web UI:** Open **`http://127.0.0.1:8000/mobile`** (or `http://<your-pc-lan-ip>:8000/mobile` on your phone's Chrome browser and tap *"Add to Home screen"*).

The mobile web page uses the same four workspaces as Android and sends selected photos to the FastAPI server. Tap **Sample** to try it without a personal photo. **Settings** includes detector selection and a link back to Desktop Studio. **Reconstruct** supports 25–90% masking. **3D Studio** requires the optional GNM server setup. Drag to rotate and pinch to zoom. Live animation needs a secure browser context such as HTTPS or localhost.

Open `/mobile?autorun=1` for the sample. Add `&tab=heatmap`, `&tab=mae` or `&tab=mesh` to start in a specific workspace. Building a 3D head requires a separate tap.

---

## Building & Installing the Standalone Android App on Google Pixel 9 (`./mobile`)

The [`./mobile`](mobile/) directory contains a native **Kotlin + Jetpack Compose (Material 3)** Android application built for the **Google Pixel 9**.

The native app uses ONNX Runtime for the existing detectors, age, attention and MAE models. Google LiteRT runs the bundled [GNM GLR v4 Edge XXS model](https://huggingface.co/google/glr-v4) on CPU. The APK requests no Internet permission. All model files are packaged at build time.

Tap **Sample** or analyze a portrait, then open **3D Studio**. Choose a face in group photos and adjust point opacity to compare with the crop. GNM predicts 729 two-dimensional positions on the selected face using an expanded 448 × 448 RGB crop. Points outside the crop are clipped. In photo mode the interpreter is released after prediction and the current result is reused across tabs.

### Offline 3D head

<img src="docs/pixel9-head.png" alt="Offline GNM Head reconstruction of the sample portrait on a Pixel 9 emulator" width="360" />

Select **3D Studio → 3D Head** after analyzing a photo. Drag to rotate, pinch to zoom, or switch to wireframe to inspect the triangles. **Reset view** restores the front view. **729 points** returns to the source portrait. The camera button follows the selected mode.

Android fits a compact [GNM Head v4](https://huggingface.co/google/gnm-v4) model to the 729 Edge XXS landmarks. The fitter estimates camera pose and adjusts the selected preset’s shape and expression coefficients to reduce landmark projection error. It returns a mesh in a standard front-facing pose with 17,821 vertices and 35,324 triangles. The model uses a fixed focal length estimate. Large head turns or occlusion can affect the fit. Depth, the back of the head and other unseen features are approximate. The desktop 1.87 GB mesh regressor is not required on Android.

#### Fit from one to three photos

The portrait selected in **Analyze** is the front view. In **3D Studio → 3D Head**, tap **Photos · 1** to add a left view, a right view or both. Each slot offers **Take photo** and **Choose photo**. Tap **Use 2 photos** or **Use 3 photos** to rebuild. Reopen **Photos** to replace or remove views. Removing both restores **Use front only**. Selecting another face or analyzing a new portrait clears the side views.

Use the same person in all photos. Keep the lighting and expression consistent and turn about 30–45° to either side. Each side photo must contain one detectable face. The app does not check identity. The offline fitter shares the shape coefficients across the photos and estimates separate expressions and camera poses. The front photo supplies the initial expression and the FAHR attention overlay.

**Photo texture** starts enabled. Android uses Google’s GNM triangle UVs to blend visible facial skin and outer eyes into one texture at the selected resolution. It favors the most direct view of each surface, with extra weight on the front portrait. The texture follows expression changes and stays in memory. Tap the chip to compare with the solid mesh. Wireframe hides the texture temporarily. Unseen areas retain solid shading. Glasses, hair, lighting changes and differences in expression can produce visible seams or doubled details.

<img src="docs/pixel9-texture.png" alt="Photo texture on the sample portrait" width="300" />
<img src="docs/pixel9-texture-profile.png" alt="Profile view showing the transition to shaded skin" width="300" />

### Offline 3D FAHR attention

<img src="docs/pixel9-attention.png" alt="FAHR attention projected onto a rotated GNM head at 80% opacity on the Pixel 9 emulator" width="360" />

Open **3D Studio → 3D Head**, tap **3D FAHR attention** and drag the opacity slider. Compare the result with **Explain** for the same face. Warm colors indicate higher relative attention in the analyzed photo. Areas outside the mapping keep their original appearance. The original 7×7 rollout is interpolated for display and cannot explain what caused a particular age estimate.

The viewer projects the fitted mesh through the original camera pose and eye-aligned crop, excludes hidden surfaces and samples the same Turbo colors as the 2D tab. Alignment is approximate near silhouettes and for large head turns. The colors follow the mesh during expression edits and live animation. The phone never runs FAHR on live frames. OBJ and GLB exports omit the overlay.

### Expressions and offline export

<img src="docs/pixel9-expressions.png" alt="Six expression sliders and local mesh export in the Pixel 9 emulator" width="360" />

In **3D Head**, tap **Expressions** and blend Smile, Surprise, Pucker, Frown, Left wink and Right wink. The preview updates as you drag. Combined values above 100% are scaled proportionally. **Reset expressions** restores the expression from the photo. **Done** enlarges the preview and keeps the blend until you leave the viewer.

Tap **Export OBJ** or **Export GLB** and choose a local folder such as Downloads. Both files store the current static mesh and vertex normals in metres, facing forward with Y up. Rotation, zoom and wireframe affect only the preview. Exports contain no photo, texture, animation or rig. The app requests local destinations only and needs no network or storage permission.

### Live 3D facial animation on Pixel 9

<img src="docs/pixel9-animation.png" alt="Offline 3D animation waiting for a face on the Pixel 9 emulator with synthetic camera input" width="360" />

1. Analyze a portrait or use **Sample**, then open **3D Studio → 3D Head**. The portrait sets the identity. A different person can drive it.
2. Tap **Start live animation** and allow camera access. Look straight ahead with a relaxed face. The first detected frame sets the reference. Tap **Recenter pose** to set it again.
3. Turn, nod, tilt, smile, pucker, frown, wink or raise your eyebrows. The head and front camera preview are mirrored. The app tracks one face and returns to neutral on face loss. Tracking starts with a new reference when a face returns.
4. **Stop live animation** restores the manual sliders and view. Changing faces, switching tabs or leaving the app releases the camera. **Export OBJ** and **Export GLB** capture the current expression in the standard forward pose. Opening the save picker stops animation.

CameraX and the bundled Edge XXS model provide 729 points. The app estimates head rotation and fits the remaining movement to six GNM expression targets on the phone. This is an approximation, especially for combined expressions, large turns and occlusions. No additional downloads, audio capture, recording or network access are required. For the live 2D overlay, switch to **729 points** first.

### Live front camera

Open **3D Studio → Start live tracking** and grant camera access. The mirrored preview follows one face at a time. When multiple people are visible, the largest detected face drives the overlay. Adjust **Point opacity** to compare the preview with and without landmarks. The rate shown is the number of frames analyzed per second.

CameraX drops stale frames while the background analyzer runs YuNet and Edge XXS. Live mode reuses the interpreter and input buffers, smooths small movements and clears the overlay on face loss. It does not record video, request audio, upload frames or run age estimation on the stream. **Stop live tracking**, changing tabs and leaving the app release the camera. The last photo remains available. Camera permission is also needed for **Camera**. Sample and gallery analysis work without it.

### 1. Export & Quantize the PyTorch Models to ONNX (`export_onnx.py`)
```powershell
.\.venv\Scripts\python.exe export_onnx.py
```
This script wraps the PyTorch models with baked-in ImageNet normalization, 12-layer Attention Rollout matrix multiplication, and MAE patch unpatchifying, applies `UINT8` dynamic weight quantization (shrinking `fahr_faceage` from `327 MB` $\rightarrow$ `82.4 MB` and `fahr_face` from `426 MB` $\rightarrow$ `107.7 MB`), and copies them into `mobile/app/src/main/assets/`.

### 2. Prepare GNM and install the standalone APK

On the build computer, use the two uv commands under [Optional web setup](#optional-web-setup) to create the GNM environment. Skip npm for Android. Then run the setup script. It verifies SHA-256 digests for the 33 MB Edge XXS asset, its landmark metadata and the GNM Head v4 archive. It reuses the local desktop cache when available or downloads missing assets from Google’s model repositories. Rerun the script after upgrading from the 11 MB asset. It creates a 20 MB head asset containing the template, packed UV coordinates, triangle indices, landmark correspondences, a facial surface mask, selected deformation components quantized to signed micrometres and six expression targets generated from the same GNM semantic sampler as desktop. Generated assets are excluded from Git. The phone needs no model downloads or Python environment.
```powershell
.\.venv-gnm\Scripts\python.exe setup_gnm_android.py
cd mobile
.\gradlew assembleDebug

# Install onto your Pixel 9 via USB or Wireless Debugging
adb install -r app\build\outputs\apk\debug\app-debug.apk

# Optional instrumentation tests on a connected test device or emulator
.\gradlew connectedDebugAndroidTest
```

---

## REST API Endpoints

Once the server is running, interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/status` | Returns runtime device (`cpu`/`cuda`), available detectors (`["yunet", "retinaface"]`), and checkpoint cache/load status. Pass `?warmup=true` to preload both models into RAM. |
| `POST` | `/api/analyze` | Multipart form upload (`file`, optional `chronological_age`, `already_cropped`, `detector_backend="yunet"|"retinaface"`). Detects & aligns all faces, predicts FaceAge, $\Delta\text{Age}$, and computes 12-layer ViT Attention Rollout heatmaps. |
| `POST` | `/api/mae` | JSON body (`aligned_face_b64`, `mask_ratio=0.75`, optional `seed`). Runs `FAHR-Face` Masked Autoencoder patch reconstruction. |

---

## Project Structure

```text
├── app.py                   # FastAPI application, CORS & REST API endpoints
├── gnm_api.py               # Optional GNM endpoints, uploads and worker lifecycle
├── gnm_worker.py            # Photo preparation, fitted cameras and mesh response
├── gnm_fit.py               # Google FirstOrderFitter pipeline for one to three photos
├── gnm_uv.py                # Shared skin and eye UV layout
├── gnm_texture.py           # Visibility tests and multi-view texture blending
├── gnm_expressions.py       # Expression targets shared by web and Android
├── setup_gnm_android.py     # Prepare the offline Android model and head assets
├── setup_gnm_live.py        # Prepare optional browser camera tracking assets
├── face_pipeline.py         # OpenCV YuNet 5-landmark detection & eye-horizontal affine alignment
├── model_service.py         # Hugging Face checkpoint loader, transformers 4.x/5.x adapter, ViT Rollout & MAE inference
├── export_onnx.py           # Exports & INT8-quantizes FAHR-FaceAge + MAE into mobile/app/src/main/assets/
├── ViTForAgeEstimation.py   # ViTForAgeRegression architecture (adapted from AIM-Harvard/FAHR-Face)
├── requirements.txt         # Python dependencies (UTF-8)
├── static/
│   ├── index.html           # Desktop Studio workspaces
│   ├── studio.css           # Responsive desktop viewer and controls
│   ├── studio.js            # Analysis, visualization and camera controls
│   ├── gnm.js               # Shared photo slots, Three.js viewer and exports
│   ├── gnm-camera.js        # Guided side capture, review and native camera fallback
│   ├── gnm-attention.js     # Front portrait attention projection
│   ├── gnm-live.js          # Browser camera tracking and expression mapping
│   ├── face-age.js          # Per-face comparisons and report generation
│   ├── mobile.html          # Mobile web workspaces using the shared Studio scripts
│   ├── mobile.css           # Phone layout, touch controls and safe-area spacing
│   ├── manifest.json        # PWA Web App Manifest for Android home screen installation
│   └── sample_face.jpg      # Synthetic studio portrait for 1-click demo testing
├── mobile/                  # Standalone Native Android App (Kotlin + Jetpack Compose + ONNX Runtime)
│   ├── build.gradle.kts
│   ├── settings.gradle.kts
│   └── app/src/main/java/com/fahrface/mobile/
│       ├── MainActivity.kt      # Native navigation and analysis state
│       ├── GnmLandmarks.kt      # Edge XXS landmarks and crop transforms
│       ├── HeadPhotos.kt        # Optional left and right photo slots
│       ├── SideCamera.kt        # CameraX side preview, timed capture and review
│       ├── HeadReconstruction.kt # Offline joint shape and pose fitting
│       ├── HeadAtlas.kt         # Photo texture blending
│       ├── HeadAttention.kt     # Projection and occlusion checks
│       ├── HeadViewer.kt        # OpenGL viewer and expression controls
│       ├── StudioComponents.kt  # Shared controls, theme and settings
│       ├── StudioViews.kt       # Analyze, Explain and Reconstruct workspaces
│       └── OnDeviceAiEngine.kt  # 100% Offline On-Device RetinaFace + YuNet + FAHR-FaceAge + MAE via onnxruntime-android
└── docs/
    ├── web-gnm-three-views.png    # Desktop fit with synthetic side views
    ├── mobile-web-gnm-picker.png  # Mobile web photo slots
    ├── desktop-*.jpg        # Desktop web workspaces
    ├── mobile-web-*.jpg     # Mobile web at 412 × 923 CSS pixels
    ├── mobile-pixel9-ui.png # Native Android Analyze on the Pixel 9 emulator
    └── pixel9-*.png         # Other Android workspaces and 3D controls
```

---

## Ethical Use & Disclaimer

This software is intended strictly for **academic research and educational exploration**.
- Predictions can vary with lighting, facial expression, camera optics, and demographic representation.
- Biological age estimates (`FAHR-FaceAge`) and $\Delta\text{Age}$ are **not medical advice** or a clinical diagnostic tool.
- Any use for discrimination, surveillance, or harmful applications is strictly prohibited.

---

## Citation & Credits

All credit for the underlying **FAHR-Face** and **FAHR-FaceAge** research and model checkpoints belongs to the **AIM-Harvard** team:

> Haugg F, Lee G, He J, et al. **Foundation artificial intelligence models for health recognition by use of face photographs (FAHR-Face): a model development and validation study.** *The Lancet Digital Health*. 2026. [doi:10.1016/j.landig.2026.101056](https://doi.org/10.1016/j.landig.2026.101056)

- **Upstream Codebase:** [AIM-Harvard/FAHR-Face](https://github.com/AIM-Harvard/FAHR-Face) (Apache License 2.0)
- **Model Checkpoints:** [fridolin22/FAHR-Face on Hugging Face](https://huggingface.co/fridolin22/FAHR-Face) (CC BY-NC-SA 4.0)
