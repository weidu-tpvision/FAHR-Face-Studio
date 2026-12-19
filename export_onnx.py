import os
import shutil
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from model_service import FAHRFaceService, CHECKPOINTS_DIR, BASE_DIR
from face_pipeline import detect_and_align_faces, ensure_yunet_model, ensure_retinaface_model


class RetinaFaceOnnxWrapper(nn.Module):
    """
    Self-contained ONNX wrapper for RetinaFace (ResNet50 backbone, 640x640):
    Input:
      input: FloatTensor [1, 3, 640, 640] in [0.0, 255.0] (RGB)
    Output:
      detections: FloatTensor [1, 16800, 15]
        - [0..3]: x1, y1, w, h
        - [4..13]: rx, ry, lx, ly, nx, ny, rmx, rmy, lmx, lmy
        - [14]: score
    """

    def __init__(self, retina_model: nn.Module) -> None:
        super().__init__()
        from retinaface.commons import postprocess

        self.model = retina_model
        anchors_fpn = {
            32: np.array([[-248.0, -248.0, 263.0, 263.0], [-120.0, -120.0, 135.0, 135.0]], dtype=np.float32),
            16: np.array([[-56.0, -56.0, 71.0, 71.0], [-24.0, -24.0, 39.0, 39.0]], dtype=np.float32),
            8: np.array([[-8.0, -8.0, 23.0, 23.0], [0.0, 0.0, 15.0, 15.0]], dtype=np.float32),
        }
        all_anchors = []
        for stride in (32, 16, 8):
            grid = 640 // stride
            plane = postprocess.anchors_plane(grid, grid, stride, anchors_fpn[stride])
            all_anchors.append(plane.reshape(-1, 4).astype(np.float32))
        anchors = np.concatenate(all_anchors, axis=0)  # [16800, 4]
        widths = anchors[:, 2:3] - anchors[:, 0:1] + 1.0
        heights = anchors[:, 3:4] - anchors[:, 1:2] + 1.0
        ctr_x = anchors[:, 0:1] + 0.5 * (widths - 1.0)
        ctr_y = anchors[:, 1:2] + 0.5 * (heights - 1.0)
        self.register_buffer("anchor_w", torch.from_numpy(widths).unsqueeze(0))
        self.register_buffer("anchor_h", torch.from_numpy(heights).unsqueeze(0))
        self.register_buffer("anchor_cx", torch.from_numpy(ctr_x).unsqueeze(0))
        self.register_buffer("anchor_cy", torch.from_numpy(ctr_y).unsqueeze(0))

    def forward(self, rgb_input: torch.Tensor):
        # retinaface_pth_model expects NHWC RGB float32 in [0..255]
        nhwc = rgb_input.permute(0, 2, 3, 1)
        net_out = self.model(nhwc)

        scores_list = []
        bbox_list = []
        landm_list = []
        for idx in range(0, 9, 3):
            cls_prob = net_out[idx][:, :, :, 2:]  # face probability for 2 anchors
            bbox_pred = net_out[idx + 1]
            landm_pred = net_out[idx + 2]
            scores_list.append(cls_prob.reshape(1, -1, 1))
            bbox_list.append(bbox_pred.reshape(1, -1, 4))
            landm_list.append(landm_pred.reshape(1, -1, 10))

        scores = torch.cat(scores_list, dim=1)
        bbox_deltas = torch.cat(bbox_list, dim=1)
        landm_deltas = torch.cat(landm_list, dim=1)

        pred_cx = bbox_deltas[:, :, 0:1] * self.anchor_w + self.anchor_cx
        pred_cy = bbox_deltas[:, :, 1:2] * self.anchor_h + self.anchor_cy
        pred_w = torch.exp(bbox_deltas[:, :, 2:3]) * self.anchor_w
        pred_h = torch.exp(bbox_deltas[:, :, 3:4]) * self.anchor_h

        x1 = torch.clamp(pred_cx - 0.5 * (pred_w - 1.0), 0.0, 639.0)
        y1 = torch.clamp(pred_cy - 0.5 * (pred_h - 1.0), 0.0, 639.0)
        x2 = torch.clamp(pred_cx + 0.5 * (pred_w - 1.0), 0.0, 639.0)
        y2 = torch.clamp(pred_cy + 0.5 * (pred_h - 1.0), 0.0, 639.0)
        bw = x2 - x1
        bh = y2 - y1

        decoded_lms = []
        for k in range(5):
            lx = landm_deltas[:, :, 2 * k : 2 * k + 1] * self.anchor_w + self.anchor_cx
            ly = landm_deltas[:, :, 2 * k + 1 : 2 * k + 2] * self.anchor_h + self.anchor_cy
            decoded_lms.extend([lx, ly])

        # Concatenate into (1, 16800, 15)
        dets = torch.cat([x1, y1, bw, bh, *decoded_lms, scores], dim=-1).float()
        return dets


class FAHRFaceAgeOnnxWrapper(nn.Module):
    """
    Self-contained ONNX wrapper for FAHR-FaceAge:
    Input:
      rgb_01: FloatTensor [1, 3, 112, 112] scaled in [0.0, 1.0]
    Outputs:
      predicted_age: FloatTensor [1]
      attention_grid_7x7: FloatTensor [7, 7] normalized in [0.0, 1.0]
    """

    def __init__(self, age_model: nn.Module) -> None:
        super().__init__()
        self.model = age_model
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer("eye50", torch.eye(50, dtype=torch.float32))

    def forward(self, rgb_01: torch.Tensor):
        pixel_values = (rgb_01 - self.mean) / self.std
        outputs = self.model(pixel_values, output_attentions=True, return_dict=True)
        predicted_age = outputs.age_output.view(1)

        rollout = self.eye50
        for layer_attn in outputs.attentions:
            attn_heads_mean = layer_attn[0].mean(dim=0)
            aug_attn = 0.5 * attn_heads_mean + 0.5 * self.eye50
            aug_attn = aug_attn / aug_attn.sum(dim=-1, keepdim=True)
            rollout = torch.matmul(aug_attn, rollout)

        cls_patch = rollout[0, 1:].reshape(7, 7)
        min_v = cls_patch.min()
        max_v = cls_patch.max()
        grid_7x7 = (cls_patch - min_v) / (max_v - min_v + 1e-6)
        return predicted_age, grid_7x7


class FAHRFaceMAEOnnxWrapper(nn.Module):
    """
    Self-contained ONNX wrapper for FAHR-Face Foundation MAE (75% masking):
    Inputs:
      rgb_01: FloatTensor [1, 3, 112, 112] scaled in [0.0, 1.0]
      noise: FloatTensor [1, 49] random uniform noise in [0.0, 1.0]
    Outputs:
      recon_rgb_01: FloatTensor [1, 3, 112, 112] reconstructed image in [0.0, 1.0]
      mask_pixel_01: FloatTensor [1, 3, 112, 112] binary patch mask in {0.0, 1.0}
      loss: FloatTensor [1] MSE reconstruction loss on masked patches
    """

    def __init__(self, mae_model: nn.Module) -> None:
        super().__init__()
        self.model = mae_model
        self.model.config.mask_ratio = 0.75
        self.model.vit.embeddings.config.mask_ratio = 0.75
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, rgb_01: torch.Tensor, noise: torch.Tensor):
        pixel_values = (rgb_01 - self.mean) / self.std
        outputs = self.model(pixel_values=pixel_values, noise=noise)
        recon_norm = self.model.unpatchify(outputs.logits)
        recon_rgb_01 = torch.clamp(recon_norm * self.std + self.mean, 0.0, 1.0)

        mask_patches = outputs.mask.unsqueeze(-1).repeat(1, 1, 16 * 16 * 3)
        mask_pixel_01 = self.model.unpatchify(mask_patches)
        loss = outputs.loss.view(1)
        return recon_rgb_01, mask_pixel_01, loss


def main() -> None:
    svc = FAHRFaceService()
    age_model = svc.ensure_age_model().cpu().eval()
    mae_model = svc.ensure_mae_model().cpu().eval()

    onnx_dir = os.path.join(CHECKPOINTS_DIR, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)

    dummy_rgb = torch.rand(1, 3, 112, 112, dtype=torch.float32)
    dummy_noise = torch.rand(1, 49, dtype=torch.float32)

    # 1. Export & Quantize FAHR-FaceAge
    age_wrapper = FAHRFaceAgeOnnxWrapper(age_model).eval()
    age_fp32_path = os.path.join(onnx_dir, "fahr_faceage_fp32.onnx")
    age_quant_path = os.path.join(onnx_dir, "fahr_faceage_int8.onnx")

    print("Exporting FAHR-FaceAge to ONNX...")
    torch.onnx.export(
        age_wrapper,
        (dummy_rgb,),
        age_fp32_path,
        input_names=["rgb_01"],
        output_names=["predicted_age", "attention_grid_7x7"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print("Quantizing FAHR-FaceAge (INT8/UINT8 dynamic quantization)...")
    quantize_dynamic(
        model_input=age_fp32_path,
        model_output=age_quant_path,
        weight_type=QuantType.QUInt8,
    )

    # 2. Export & Quantize FAHR-Face MAE
    mae_wrapper = FAHRFaceMAEOnnxWrapper(mae_model).eval()
    mae_fp32_path = os.path.join(onnx_dir, "fahr_face_mae_fp32.onnx")
    mae_quant_path = os.path.join(onnx_dir, "fahr_face_mae_int8.onnx")

    print("Exporting FAHR-Face MAE to ONNX...")
    torch.onnx.export(
        mae_wrapper,
        (dummy_rgb, dummy_noise),
        mae_fp32_path,
        input_names=["rgb_01", "noise"],
        output_names=["recon_rgb_01", "mask_pixel_01", "loss"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print("Quantizing FAHR-Face MAE (INT8/UINT8 dynamic quantization)...")
    quantize_dynamic(
        model_input=mae_fp32_path,
        model_output=mae_quant_path,
        weight_type=QuantType.QUInt8,
    )

    # 3. Export & Quantize RetinaFace ResNet50
    print("Exporting RetinaFace to ONNX...")
    retina_model = ensure_retinaface_model().eval()
    retina_wrapper = RetinaFaceOnnxWrapper(retina_model).eval()
    retina_fp32_path = os.path.join(onnx_dir, "retinaface_fp32.onnx")
    retina_quant_path = os.path.join(onnx_dir, "retinaface_int8.onnx")

    dummy_retina_rgb = torch.rand(1, 3, 640, 640, dtype=torch.float32)
    torch.onnx.export(
        retina_wrapper,
        (dummy_retina_rgb,),
        retina_fp32_path,
        input_names=["input"],
        output_names=["detections"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print("Quantizing RetinaFace (INT8/UINT8 dynamic quantization)...")
    quantize_dynamic(
        model_input=retina_fp32_path,
        model_output=retina_quant_path,
        weight_type=QuantType.QUInt8,
    )

    # 4. Verify Numerical Accuracy on static/sample_face.jpg
    sample_img = Image.open("static/sample_face.jpg")
    faces = detect_and_align_faces(sample_img)
    aligned_pil = faces[0]["aligned_pil"].convert("RGB").resize((112, 112), Image.Resampling.BILINEAR)
    rgb_np = (np.array(aligned_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

    with torch.inference_mode():
        pt_age, pt_grid = age_wrapper(torch.from_numpy(rgb_np))

    sess_age = ort.InferenceSession(age_quant_path, providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    ort_age, ort_grid = sess_age.run(None, {"rgb_01": rgb_np})
    age_ms = (time.perf_counter() - t0) * 1000

    sess_mae = ort.InferenceSession(mae_quant_path, providers=["CPUExecutionProvider"])
    noise_np = np.random.RandomState(42).rand(1, 49).astype(np.float32)
    t0 = time.perf_counter()
    ort_recon, ort_mask, ort_loss = sess_mae.run(None, {"rgb_01": rgb_np, "noise": noise_np})
    mae_ms = (time.perf_counter() - t0) * 1000

    age_mb = os.path.getsize(age_quant_path) / (1024 * 1024)
    mae_mb = os.path.getsize(mae_quant_path) / (1024 * 1024)
    retina_mb = os.path.getsize(retina_quant_path) / (1024 * 1024)

    # 5. Copy quantized ONNX models + YuNet + sample portrait into Android assets
    android_assets = os.path.join(BASE_DIR, "mobile", "app", "src", "main", "assets")
    os.makedirs(android_assets, exist_ok=True)
    yunet_path = ensure_yunet_model()
    shutil.copy2(yunet_path, os.path.join(android_assets, "face_detection_yunet_2023mar.onnx"))
    shutil.copy2(retina_quant_path, os.path.join(android_assets, "retinaface_int8.onnx"))
    shutil.copy2(age_quant_path, os.path.join(android_assets, "fahr_faceage_int8.onnx"))
    shutil.copy2(mae_quant_path, os.path.join(android_assets, "fahr_face_mae_int8.onnx"))
    shutil.copy2(
        os.path.join(BASE_DIR, "static", "sample_face.jpg"),
        os.path.join(android_assets, "sample_face.jpg"),
    )

    # Remove intermediate unquantized FP32 ONNX files to save disk space
    for tmp_f in (age_fp32_path, mae_fp32_path, retina_fp32_path):
        if os.path.exists(tmp_f):
            os.remove(tmp_f)

    print(f"=== ONNX Quantized Export Summary ===")
    print(f"retinaface_int8.onnx   : {retina_mb:.1f} MB | ResNet50 640x640 detection & 5-point alignment")
    print(f"fahr_faceage_int8.onnx : {age_mb:.1f} MB | PyTorch Age={pt_age.item():.2f}, ONNX INT8 Age={ort_age[0]:.2f} ({age_ms:.1f} ms)")
    print(f"fahr_face_mae_int8.onnx: {mae_mb:.1f} MB | MAE Loss={ort_loss[0]:.4f}, Masked Patches={int(ort_mask.sum() / (16*16*3))} ({mae_ms:.1f} ms)")
    print(f"Bundled assets copied to: {android_assets}")


if __name__ == "__main__":
    main()
