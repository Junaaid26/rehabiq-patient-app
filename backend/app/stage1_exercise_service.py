"""
RehabIQ FastAPI Backend — Stage 1 Exercise Recognition Service (Stage1_GRU v1)
==============================================================================
Loads the deployed zero-dependency float32-JSON Stage 1 GRU weights from
`model/stage1_exercise_recognition/stage1_exercise_gru_weights.json` and runs
bit-exact NumPy inference (`<= 1e-5` max abs diff vs Keras) across all 8
harmonized RehabIQ exercises (5 MobiPhysio + 3 REHAB24-6).
"""

import base64
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_STAGE1_MODELS_DIR = os.path.join(
    PROJECT_ROOT, "model", "stage1_exercise_recognition"
)


def _decode_f32(obj: Dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(obj["b64"])
    return np.frombuffer(raw, dtype="<f4").reshape(obj["shape"]).copy()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def resample_sequence_uniform_144(
    seq_xyz: np.ndarray, valid_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    if valid_mask is not None:
        valid_pts = seq_xyz[np.asarray(valid_mask, dtype=bool)]
    else:
        valid_pts = seq_xyz
    L = len(valid_pts)
    if L == 0:
        raise ValueError("pose_sequence contains zero valid frames.")
    if L == 144:
        return valid_pts.astype(np.float32)
    if L < 2:
        return np.repeat(valid_pts[:1], 144, axis=0).astype(np.float32)
    src_t = np.linspace(0.0, 1.0, L)
    dst_t = np.linspace(0.0, 1.0, 144)
    flat = valid_pts.reshape(L, -1)
    out = np.empty((144, flat.shape[1]), dtype=np.float32)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(dst_t, src_t, flat[:, c])
    return out.reshape(144, 17, 3)


def normalize_torso_scale(xyz_144: np.ndarray) -> np.ndarray:
    P = xyz_144.copy().astype(np.float32)
    mid_hip = 0.5 * (P[:, 11:12, :] + P[:, 12:13, :])
    P = P - mid_hip
    mid_sh = 0.5 * (P[:, 5, :] + P[:, 6, :])
    torso_lens = np.linalg.norm(mid_sh, axis=-1)
    med_len = (
        float(np.median(torso_lens[torso_lens > 1e-4]))
        if np.any(torso_lens > 1e-4)
        else 1.0
    )
    P = P / max(med_len, 1e-3)
    return np.clip(P, -4.0, 4.0)


def _angle_3pts(a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    v1, v2 = a - b, c - b
    n1 = np.linalg.norm(v1, axis=-1) + eps
    n2 = np.linalg.norm(v2, axis=-1) + eps
    return np.arccos(np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0, 1.0)) / np.pi


def build_stage1_features(xyz_144: np.ndarray) -> np.ndarray:
    """Compute (144, 67) harmonized Stage 1 features from (144, 17, 3) torso-scaled xyz."""
    P = xyz_144[None, :, :, :]
    l_sh, r_sh = P[:, :, 5], P[:, :, 6]
    l_el, r_el = P[:, :, 7], P[:, :, 8]
    l_wr, r_wr = P[:, :, 9], P[:, :, 10]
    l_hip, r_hip = P[:, :, 11], P[:, :, 12]
    l_kn, r_kn = P[:, :, 13], P[:, :, 14]
    l_an, r_an = P[:, :, 15], P[:, :, 16]
    mid_sh = 0.5 * (l_sh + r_sh)
    mid_hip = 0.5 * (l_hip + r_hip)
    torso_vec = mid_sh - mid_hip
    torso_norm = np.linalg.norm(torso_vec, axis=-1) + 1e-6

    kin = np.stack(
        [
            _angle_3pts(l_hip, l_sh, l_el),
            _angle_3pts(r_hip, r_sh, r_el),
            _angle_3pts(l_sh, l_el, l_wr),
            _angle_3pts(r_sh, r_el, r_wr),
            _angle_3pts(l_sh, l_hip, l_kn),
            _angle_3pts(r_sh, r_hip, r_kn),
            _angle_3pts(l_hip, l_kn, l_an),
            _angle_3pts(r_hip, r_kn, r_an),
            _angle_3pts(l_an, mid_hip, r_an),
            torso_vec[..., 0] / torso_norm,
            torso_vec[..., 1] / torso_norm,
            l_wr[..., 1] - l_sh[..., 1],
            r_wr[..., 1] - r_sh[..., 1],
            np.linalg.norm(l_wr - r_wr, axis=-1),
            np.linalg.norm(l_an - r_an, axis=-1),
            np.abs(l_kn[..., 1] - r_kn[..., 1]),
        ],
        axis=-1,
    ).astype(np.float32)

    return np.concatenate([P.reshape(1, 144, 51).astype(np.float32), kin], axis=-1)[0]


def _conv1d_same_stride2_relu(
    x: np.ndarray, kf: np.ndarray, bias: np.ndarray, k_size: int
) -> np.ndarray:
    T, _ = x.shape
    stride = 2
    out_len = (T + stride - 1) // stride
    pad_total = max((out_len - 1) * stride + k_size - T, 0)
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    xp = np.pad(x, ((pad_left, pad_right), (0, 0)), mode="constant", constant_values=0.0)
    out = np.empty((out_len, bias.shape[0]), dtype=np.float32)
    for t in range(out_len):
        s = t * stride
        out[t] = np.maximum(xp[s : s + k_size].reshape(-1) @ kf + bias, 0.0)
    return out


def _gru_layer(
    x: np.ndarray,
    kernel: np.ndarray,
    recurrent_kernel: np.ndarray,
    b_in: np.ndarray,
    b_rec: np.ndarray,
    go_backwards: bool = False,
    return_sequences: bool = True,
) -> np.ndarray:
    T, _ = x.shape
    U = recurrent_kernel.shape[0]
    h = np.zeros((U,), dtype=np.float32)
    seq = x[::-1] if go_backwards else x
    outputs = np.empty((T, U), dtype=np.float32) if return_sequences else None
    for t in range(T):
        mx = seq[t] @ kernel + b_in
        mr = h @ recurrent_kernel + b_rec
        z = _sigmoid(mx[:U] + mr[:U])
        r = _sigmoid(mx[U : 2 * U] + mr[U : 2 * U])
        hh = np.tanh(mx[2 * U :] + r * mr[2 * U :])
        h = z * h + (1.0 - z) * hh
        if return_sequences:
            outputs[t] = h
    return outputs if return_sequences else h


class Stage1ExerciseBackendService:
    """Thread-safe, zero-TF pure-NumPy inference service for Stage 1 Exercise Recognition."""

    def __init__(self, models_dir: str = DEFAULT_STAGE1_MODELS_DIR):
        self.models_dir = models_dir
        self._loaded = False
        self._manifest: Dict[str, Any] = {}
        self._artifact: Dict[str, Any] = {}
        self._mu: Optional[np.ndarray] = None
        self._sd: Optional[np.ndarray] = None
        self._w: Dict[str, Any] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        weights_path = os.path.join(self.models_dir, "stage1_exercise_gru_weights.json")
        manifest_path = os.path.join(self.models_dir, "deployment_manifest.json")
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(
                f"Stage 1 weights artifact not found at {weights_path}"
            )
        with open(weights_path, "r", encoding="utf-8") as f:
            self._artifact = json.load(f)
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                self._manifest = json.load(f)
        else:
            self._manifest = {
                "model_name": self._artifact.get("model_name"),
                "model_version": self._artifact.get("model_version"),
                "classes": self._artifact.get("classes", []),
            }

        self._mu = np.asarray(self._artifact["scaler_mean"], dtype=np.float32).reshape(1, -1)
        self._sd = np.asarray(self._artifact["scaler_std"], dtype=np.float32).reshape(1, -1)

        wb = self._artifact["weights"]
        ck = _decode_f32(wb["conv1d"]["kernel"])
        k_size, c_in, c_out = ck.shape
        bn_v = _decode_f32(wb["bn"]["moving_variance"])
        bn_inv = 1.0 / np.sqrt(bn_v + float(wb["bn"]["epsilon"]))
        fw_b = _decode_f32(wb["bigru_fwd"]["bias"])
        bw_b = _decode_f32(wb["bigru_bwd"]["bias"])
        g2_b = _decode_f32(wb["gru2"]["bias"])

        self._w = {
            "k_size": k_size,
            "conv_kf": ck.reshape(k_size * c_in, c_out),
            "conv_b": _decode_f32(wb["conv1d"]["bias"]),
            "bn_scale": _decode_f32(wb["bn"]["gamma"]) * bn_inv,
            "bn_mean": _decode_f32(wb["bn"]["moving_mean"]),
            "bn_beta": _decode_f32(wb["bn"]["beta"]),
            "fw_k": _decode_f32(wb["bigru_fwd"]["kernel"]),
            "fw_rk": _decode_f32(wb["bigru_fwd"]["recurrent_kernel"]),
            "fw_bi": fw_b[0],
            "fw_br": fw_b[1],
            "bw_k": _decode_f32(wb["bigru_bwd"]["kernel"]),
            "bw_rk": _decode_f32(wb["bigru_bwd"]["recurrent_kernel"]),
            "bw_bi": bw_b[0],
            "bw_br": bw_b[1],
            "g2_k": _decode_f32(wb["gru2"]["kernel"]),
            "g2_rk": _decode_f32(wb["gru2"]["recurrent_kernel"]),
            "g2_bi": g2_b[0],
            "g2_br": g2_b[1],
            "d1_k": _decode_f32(wb["dense1"]["kernel"]),
            "d1_b": _decode_f32(wb["dense1"]["bias"]),
            "do_k": _decode_f32(wb["dense_out"]["kernel"]),
            "do_b": _decode_f32(wb["dense_out"]["bias"]),
        }
        self._loaded = True

    def get_manifest(self) -> Dict[str, Any]:
        self._ensure_loaded()
        return self._manifest

    def predict(
        self,
        pose_sequence: Any,
        valid_mask: Optional[Any] = None,
        confidence_threshold: Optional[float] = None,
        expected_app_exercise_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._ensure_loaded()
        if pose_sequence is None:
            raise ValueError("Missing required field 'pose_sequence'.")

        t0 = time.perf_counter()
        arr = np.asarray(pose_sequence, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == 68:
            arr = arr.reshape(-1, 17, 4)
        elif arr.ndim == 2 and arr.shape[1] == 51:
            arr = arr.reshape(-1, 17, 3)

        if arr.ndim != 3 or arr.shape[1] != 17 or arr.shape[2] not in (3, 4):
            raise ValueError(
                f"Expected pose_sequence shape (T, 17, 3), (T, 17, 4), or (T, 68); got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("pose_sequence contains NaN or Inf values.")

        xyz = arr[:, :, :3]
        vm = np.asarray(valid_mask, dtype=bool) if valid_mask is not None else None
        if vm is not None and len(vm) != len(xyz):
            raise ValueError(
                f"valid_mask length ({len(vm)}) must match pose_sequence frames ({len(xyz)})."
            )

        xyz_144 = normalize_torso_scale(resample_sequence_uniform_144(xyz, vm))
        feat = (build_stage1_features(xyz_144) - self._mu) / self._sd

        w = self._w
        x = _conv1d_same_stride2_relu(feat, w["conv_kf"], w["conv_b"], w["k_size"])
        x = (x - w["bn_mean"]) * w["bn_scale"] + w["bn_beta"]
        fw = _gru_layer(x, w["fw_k"], w["fw_rk"], w["fw_bi"], w["fw_br"], False, True)
        bw = _gru_layer(x, w["bw_k"], w["bw_rk"], w["bw_bi"], w["bw_br"], True, True)[::-1]
        bi = np.concatenate([fw, bw], axis=-1)
        h2 = _gru_layer(bi, w["g2_k"], w["g2_rk"], w["g2_bi"], w["g2_br"], False, False)
        d1 = np.maximum(h2 @ w["d1_k"] + w["d1_b"], 0.0)
        logits = d1 @ w["do_k"] + w["do_b"]
        logits = logits - np.max(logits)
        exps = np.exp(logits)
        probs = (exps / np.sum(exps)).astype(np.float32)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        top_idx = int(np.argmax(probs))
        top_conf = float(probs[top_idx])
        threshold = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else float(self._artifact.get("confidence_threshold", 0.75))
        )
        ex_name = self._artifact["id_to_label"][str(top_idx)]
        app_id = int(self._artifact["app_exercise_id_map"][ex_name])
        is_confident = top_conf >= threshold

        matches_expected: Optional[bool] = None
        if expected_app_exercise_id is not None and is_confident:
            matches_expected = app_id == int(expected_app_exercise_id)

        return {
            "predicted_exercise": ex_name if is_confident else "Unknown",
            "top_candidate_exercise": ex_name,
            "class_id": top_idx,
            "app_exercise_id": app_id if is_confident else None,
            "top_candidate_app_exercise_id": app_id,
            "confidence": round(top_conf, 6),
            "confidence_threshold": threshold,
            "is_confident": is_confident,
            "matches_expected": matches_expected,
            "stage2_target": self._artifact["stage2_routing_targets"][ex_name]
            if is_confident
            else None,
            "all_probabilities": {
                self._artifact["id_to_label"][str(i)]: round(float(probs[i]), 6)
                for i in range(len(probs))
            },
            "valid_frame_count": int(np.sum(vm)) if vm is not None else int(len(xyz)),
            "latency_ms": latency_ms,
            "model_version": self._artifact.get("model_version", "1.0.0"),
        }


stage1_exercise_backend_service = Stage1ExerciseBackendService()
