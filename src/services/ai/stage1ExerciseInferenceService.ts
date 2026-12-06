import { NormalizedPoseFrame } from '../../types';
import { MOBIPHYSIO_17_JOINT_ORDER } from './mobiphysioModelConfig';
import {
  getStage1ExerciseByAppId,
  getStage1ExerciseByClassId,
  STAGE1_MODEL_CONFIG,
  Stage1ExerciseKey,
  Stage2RoutingTarget,
} from './stage1ExerciseModelConfig';

export interface EncodedFloat32Tensor {
  shape: number[];
  dtype: 'float32';
  b64: string;
}

export interface Stage1GruWeightsArtifact {
  model_name: string;
  model_version: string;
  architecture: string;
  trainable_params: number;
  sequence_length: number;
  feature_dim: number;
  confidence_threshold: number;
  min_consecutive_windows: number;
  min_live_frames: number;
  classes: Stage1ExerciseKey[];
  id_to_label: Record<string, Stage1ExerciseKey>;
  label_to_id: Record<Stage1ExerciseKey, number>;
  app_exercise_id_map: Record<Stage1ExerciseKey, number>;
  stage2_routing_targets: Record<Stage1ExerciseKey, Stage2RoutingTarget>;
  scaler_mean: number[];
  scaler_std: number[];
  weights: {
    conv1d: {
      kernel: EncodedFloat32Tensor;
      bias: EncodedFloat32Tensor;
      strides: number;
      padding: string;
      activation: string;
    };
    bn: {
      gamma: EncodedFloat32Tensor;
      beta: EncodedFloat32Tensor;
      moving_mean: EncodedFloat32Tensor;
      moving_variance: EncodedFloat32Tensor;
      epsilon: number;
    };
    bigru_fwd: {
      kernel: EncodedFloat32Tensor;
      recurrent_kernel: EncodedFloat32Tensor;
      bias: EncodedFloat32Tensor;
      units: number;
      reset_after: boolean;
    };
    bigru_bwd: {
      kernel: EncodedFloat32Tensor;
      recurrent_kernel: EncodedFloat32Tensor;
      bias: EncodedFloat32Tensor;
      units: number;
      reset_after: boolean;
    };
    gru2: {
      kernel: EncodedFloat32Tensor;
      recurrent_kernel: EncodedFloat32Tensor;
      bias: EncodedFloat32Tensor;
      units: number;
      reset_after: boolean;
    };
    dense1: {
      kernel: EncodedFloat32Tensor;
      bias: EncodedFloat32Tensor;
      activation: string;
    };
    dense_out: {
      kernel: EncodedFloat32Tensor;
      bias: EncodedFloat32Tensor;
      activation: string;
    };
  };
}

export interface Stage1PredictionResult {
  success: boolean;
  /** Predicted canonical exercise name when confidence >= threshold; otherwise 'Unknown'. */
  predictedExercise: Stage1ExerciseKey | 'Unknown';
  /** Top argmax exercise class even if below threshold. */
  topCandidateExercise: Stage1ExerciseKey | null;
  classId: number | null;
  appExerciseId: number | null;
  topCandidateAppExerciseId: number | null;
  displayNameEn: string | null;
  displayNameUr: string | null;
  confidence: number | null;
  confidenceThreshold: number;
  isConfident: boolean;
  stage2Target: Stage2RoutingTarget | null;
  probabilities: number[] | null;
  allProbabilities: Record<Stage1ExerciseKey, number> | null;
  validFrameCount: number;
  latencyMs: number | null;
  modelVersion: string;
  errorMessage?: string;
}

export type Stage1GuardVerdict =
  | 'unsupported'
  | 'buffering'
  | 'scanning'
  | 'verified'
  | 'mismatch'
  | 'detected_unlocked'
  | 'detected_locked'
  | 'error';

export interface Stage1StabilitySnapshot {
  verdict: Stage1GuardVerdict;
  rawPrediction: Stage1PredictionResult | null;
  confirmedExerciseKey: Stage1ExerciseKey | null;
  confirmedAppExerciseId: number | null;
  confirmedDisplayNameEn: string | null;
  confirmedDisplayNameUr: string | null;
  confirmedConfidence: number | null;
  consecutiveMatches: number;
  requiredConsecutive: number;
}

interface DecodedStage1Weights {
  mu: Float32Array;
  sd: Float32Array;
  kSize: number;
  cIn: number;
  cOut: number;
  convKernel: Float32Array; // [kSize * cIn, cOut]
  convBias: Float32Array; // [cOut]
  bnMean: Float32Array; // [cOut]
  bnScale: Float32Array; // gamma / sqrt(var + eps)
  bnBeta: Float32Array; // [cOut]
  fwUnits: number;
  fwKernel: Float32Array; // [cOut, 3*fwUnits]
  fwRecKernel: Float32Array; // [fwUnits, 3*fwUnits]
  fwBiasIn: Float32Array; // [3*fwUnits]
  fwBiasRec: Float32Array; // [3*fwUnits]
  bwUnits: number;
  bwKernel: Float32Array;
  bwRecKernel: Float32Array;
  bwBiasIn: Float32Array;
  bwBiasRec: Float32Array;
  g2Units: number;
  g2InDim: number;
  g2Kernel: Float32Array; // [2*fwUnits, 3*g2Units]
  g2RecKernel: Float32Array; // [g2Units, 3*g2Units]
  g2BiasIn: Float32Array;
  g2BiasRec: Float32Array;
  d1Out: number;
  d1Kernel: Float32Array; // [g2Units, d1Out]
  d1Bias: Float32Array;
  doOut: number;
  doKernel: Float32Array; // [d1Out, doOut]
  doBias: Float32Array;
}

const BASE64_LOOKUP = (() => {
  const chars =
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const table = new Uint8Array(256);
  table.fill(255);
  for (let i = 0; i < chars.length; i++) {
    table[chars.charCodeAt(i)] = i;
  }
  return table;
})();

/** Pure JS base64 -> Float32Array decoder (works identically in Hermes, V8, and Jest). */
export function decodeBase64Float32(b64: string): Float32Array {
  let len = b64.length;
  while (len > 0 && b64.charCodeAt(len - 1) === 61) {
    len--;
  }
  const byteLen = (len * 3) >> 2;
  const bytes = new Uint8Array(byteLen);
  let p = 0;
  let i = 0;
  while (i < len) {
    const a = BASE64_LOOKUP[b64.charCodeAt(i++)];
    const b = i < len ? BASE64_LOOKUP[b64.charCodeAt(i++)] : 0;
    const c = i < len ? BASE64_LOOKUP[b64.charCodeAt(i++)] : 0;
    const d = i < len ? BASE64_LOOKUP[b64.charCodeAt(i++)] : 0;
    const triple = (a << 18) | (b << 12) | (c << 6) | d;
    if (p < byteLen) bytes[p++] = (triple >> 16) & 255;
    if (p < byteLen) bytes[p++] = (triple >> 8) & 255;
    if (p < byteLen) bytes[p++] = triple & 255;
  }
  return new Float32Array(bytes.buffer, bytes.byteOffset, byteLen / 4);
}

function sigmoid(x: number): number {
  const clamped = x < -40 ? -40 : x > 40 ? 40 : x;
  return 1 / (1 + Math.exp(-clamped));
}

function computeMedian(values: number[]): number {
  if (values.length === 0) return 1.0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 0
    ? 0.5 * (sorted[mid - 1] + sorted[mid])
    : sorted[mid];
}

function norm3(dx: number, dy: number, dz: number): number {
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function angle3Pts(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
): number {
  const v1x = ax - bx;
  const v1y = ay - by;
  const v1z = az - bz;
  const v2x = cx - bx;
  const v2y = cy - by;
  const v2z = cz - bz;
  const n1 = norm3(v1x, v1y, v1z) + 1e-6;
  const n2 = norm3(v2x, v2y, v2z) + 1e-6;
  const dot = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2);
  const clipped = dot < -1 ? -1 : dot > 1 ? 1 : dot;
  return Math.acos(clipped) / Math.PI;
}

/**
 * Uniformly resamples raw (L, 17, 3) flat float32 array to (144, 17, 3) via linear interpolation,
 * matching `resample_sequence_uniform_144` in Python exactly.
 */
export function resampleSequenceUniform144(
  validXyzFlat: Float32Array,
  frameCount: number,
): Float32Array {
  const T = STAGE1_MODEL_CONFIG.SEQUENCE_LENGTH;
  const stride = 51; // 17 * 3
  const out = new Float32Array(T * stride);

  if (frameCount === T) {
    out.set(validXyzFlat.subarray(0, T * stride));
    return out;
  }
  if (frameCount === 1) {
    for (let t = 0; t < T; t++) {
      out.set(validXyzFlat.subarray(0, stride), t * stride);
    }
    return out;
  }

  const maxSrc = frameCount - 1;
  const scale = maxSrc / (T - 1);
  for (let t = 0; t < T; t++) {
    const pos = t * scale;
    const i0 = Math.floor(pos);
    const i1 = i0 < maxSrc ? i0 + 1 : maxSrc;
    const alpha = pos - i0;
    const base0 = i0 * stride;
    const base1 = i1 * stride;
    const dst = t * stride;
    for (let c = 0; c < stride; c++) {
      out[dst + c] =
        validXyzFlat[base0 + c] * (1 - alpha) + validXyzFlat[base1 + c] * alpha;
    }
  }
  return out;
}

/**
 * Applies mid-hip centering + sequence median torso-length scaling + [-4, 4] clipping,
 * matching `normalize_torso_scale` in Python exactly.
 */
export function normalizeStage1TorsoScale(xyz144: Float32Array): Float32Array {
  const T = STAGE1_MODEL_CONFIG.SEQUENCE_LENGTH;
  const centered = new Float32Array(T * 51);
  const validTorsoLens: number[] = [];

  for (let t = 0; t < T; t++) {
    const fBase = t * 51;
    const lh = fBase + 11 * 3;
    const rh = fBase + 12 * 3;
    const mhx = 0.5 * (xyz144[lh] + xyz144[rh]);
    const mhy = 0.5 * (xyz144[lh + 1] + xyz144[rh + 1]);
    const mhz = 0.5 * (xyz144[lh + 2] + xyz144[rh + 2]);

    for (let j = 0; j < 17; j++) {
      const idx = fBase + j * 3;
      centered[idx] = xyz144[idx] - mhx;
      centered[idx + 1] = xyz144[idx + 1] - mhy;
      centered[idx + 2] = xyz144[idx + 2] - mhz;
    }

    const ls = fBase + 5 * 3;
    const rs = fBase + 6 * 3;
    const msx = 0.5 * (centered[ls] + centered[rs]);
    const msy = 0.5 * (centered[ls + 1] + centered[rs + 1]);
    const msz = 0.5 * (centered[ls + 2] + centered[rs + 2]);
    const len = norm3(msx, msy, msz);
    if (len > 1e-4) {
      validTorsoLens.push(len);
    }
  }

  const medLen = validTorsoLens.length > 0 ? computeMedian(validTorsoLens) : 1.0;
  const invScale = 1.0 / Math.max(medLen, 1e-3);

  for (let i = 0; i < centered.length; i++) {
    const v = centered[i] * invScale;
    centered[i] = v < -4 ? -4 : v > 4 ? 4 : v;
  }
  return centered;
}

/**
 * Builds the exact (144, 67) harmonized Stage 1 feature matrix:
 * 51 normalized XYZ coordinates + 16 scale/aspect-robust kinematic features.
 */
export function buildStage1Features(normXyz144: Float32Array): Float32Array {
  const T = STAGE1_MODEL_CONFIG.SEQUENCE_LENGTH;
  const D = STAGE1_MODEL_CONFIG.FEATURE_DIM; // 67
  const out = new Float32Array(T * D);

  for (let t = 0; t < T; t++) {
    const pBase = t * 51;
    const oBase = t * D;

    // 0..50: normalized XYZ
    for (let c = 0; c < 51; c++) {
      out[oBase + c] = normXyz144[pBase + c];
    }

    const jx = (j: number) => normXyz144[pBase + j * 3];
    const jy = (j: number) => normXyz144[pBase + j * 3 + 1];
    const jz = (j: number) => normXyz144[pBase + j * 3 + 2];

    const lsx = jx(5), lsy = jy(5), lsz = jz(5);
    const rsx = jx(6), rsy = jy(6), rsz = jz(6);
    const lex = jx(7), ley = jy(7), lez = jz(7);
    const rex = jx(8), rey = jy(8), rez = jz(8);
    const lwx = jx(9), lwy = jy(9), lwz = jz(9);
    const rwx = jx(10), rwy = jy(10), rwz = jz(10);
    const lhx = jx(11), lhy = jy(11), lhz = jz(11);
    const rhx = jx(12), rhy = jy(12), rhz = jz(12);
    const lkx = jx(13), lky = jy(13), lkz = jz(13);
    const rkx = jx(14), rky = jy(14), rkz = jz(14);
    const lax = jx(15), lay = jy(15), laz = jz(15);
    const rax = jx(16), ray = jy(16), raz = jz(16);

    const msx = 0.5 * (lsx + rsx);
    const msy = 0.5 * (lsy + rsy);
    const msz = 0.5 * (lsz + rsz);
    const mhx = 0.5 * (lhx + rhx);
    const mhy = 0.5 * (lhy + rhy);
    const mhz = 0.5 * (lhz + rhz);

    const tvx = msx - mhx;
    const tvy = msy - mhy;
    const tvz = msz - mhz;
    const tNorm = norm3(tvx, tvy, tvz) + 1e-6;

    out[oBase + 51] = angle3Pts(lhx, lhy, lhz, lsx, lsy, lsz, lex, ley, lez);
    out[oBase + 52] = angle3Pts(rhx, rhy, rhz, rsx, rsy, rsz, rex, rey, rez);
    out[oBase + 53] = angle3Pts(lsx, lsy, lsz, lex, ley, lez, lwx, lwy, lwz);
    out[oBase + 54] = angle3Pts(rsx, rsy, rsz, rex, rey, rez, rwx, rwy, rwz);
    out[oBase + 55] = angle3Pts(lsx, lsy, lsz, lhx, lhy, lhz, lkx, lky, lkz);
    out[oBase + 56] = angle3Pts(rsx, rsy, rsz, rhx, rhy, rhz, rkx, rky, rkz);
    out[oBase + 57] = angle3Pts(lhx, lhy, lhz, lkx, lky, lkz, lax, lay, laz);
    out[oBase + 58] = angle3Pts(rhx, rhy, rhz, rkx, rky, rkz, rax, ray, raz);
    out[oBase + 59] = angle3Pts(lax, lay, laz, mhx, mhy, mhz, rax, ray, raz);
    out[oBase + 60] = tvx / tNorm;
    out[oBase + 61] = tvy / tNorm;
    out[oBase + 62] = lwy - lsy;
    out[oBase + 63] = rwy - rsy;
    out[oBase + 64] = norm3(lwx - rwx, lwy - rwy, lwz - rwz);
    out[oBase + 65] = norm3(lax - rax, lay - ray, laz - raz);
    out[oBase + 66] = Math.abs(lky - rky);
  }

  return out;
}

/** Extracts flat (N, 17, 3) float32 array from live RehabIQ NormalizedPoseFrame objects. */
export function extractValidXyzFromPoseFrames(
  frames: NormalizedPoseFrame[],
): { xyzFlat: Float32Array; validCount: number } {
  const validFrames: NormalizedPoseFrame[] = [];
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (!f || !f.joints) continue;
    let ok = true;
    for (let j = 0; j < 17; j++) {
      const pt = f.joints[MOBIPHYSIO_17_JOINT_ORDER[j]];
      if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) {
        ok = false;
        break;
      }
      if (pt.z !== undefined && !Number.isFinite(pt.z)) {
        ok = false;
        break;
      }
    }
    if (ok) {
      validFrames.push(f);
    }
  }

  const out = new Float32Array(validFrames.length * 51);
  for (let t = 0; t < validFrames.length; t++) {
    const f = validFrames[t];
    const base = t * 51;
    for (let j = 0; j < 17; j++) {
      const pt = f.joints[MOBIPHYSIO_17_JOINT_ORDER[j]];
      out[base + j * 3] = pt.x;
      out[base + j * 3 + 1] = pt.y;
      out[base + j * 3 + 2] = pt.z ?? 0;
    }
  }
  return { xyzFlat: out, validCount: validFrames.length };
}

function runGruLayer(
  x: Float32Array,
  T: number,
  inDim: number,
  units: number,
  kernel: Float32Array,
  recKernel: Float32Array,
  biasIn: Float32Array,
  biasRec: Float32Array,
  goBackwards: boolean,
  returnSequences: boolean,
): Float32Array {
  const U3 = units * 3;
  const h = new Float32Array(units);
  const mx = new Float32Array(U3);
  const mr = new Float32Array(U3);
  const outputs = returnSequences ? new Float32Array(T * units) : h;

  for (let step = 0; step < T; step++) {
    const tSrc = goBackwards ? T - 1 - step : step;
    const xOff = tSrc * inDim;

    // mx = x_t @ kernel + biasIn
    for (let j = 0; j < U3; j++) {
      mx[j] = biasIn[j];
    }
    for (let i = 0; i < inDim; i++) {
      const xv = x[xOff + i];
      if (xv === 0) continue;
      const kOff = i * U3;
      for (let j = 0; j < U3; j++) {
        mx[j] += xv * kernel[kOff + j];
      }
    }

    // mr = h @ recKernel + biasRec
    for (let j = 0; j < U3; j++) {
      mr[j] = biasRec[j];
    }
    for (let i = 0; i < units; i++) {
      const hv = h[i];
      if (hv === 0) continue;
      const rOff = i * U3;
      for (let j = 0; j < U3; j++) {
        mr[j] += hv * recKernel[rOff + j];
      }
    }

    // Keras GRU (reset_after=True): gates [z, r, h_tilde]
    for (let u = 0; u < units; u++) {
      const z = sigmoid(mx[u] + mr[u]);
      const r = sigmoid(mx[units + u] + mr[units + u]);
      const hh = Math.tanh(mx[2 * units + u] + r * mr[2 * units + u]);
      h[u] = z * h[u] + (1 - z) * hh;
    }

    if (returnSequences) {
      // For backward layer, store reversed into chronological slot tSrc
      const outOff = (goBackwards ? tSrc : step) * units;
      outputs.set(h, outOff);
    }
  }

  return outputs;
}

function decodeWeightsArtifact(
  artifact: Stage1GruWeightsArtifact,
): DecodedStage1Weights {
  const wb = artifact.weights;
  const [kSize, cIn, cOut] = wb.conv1d.kernel.shape;
  const bnGamma = decodeBase64Float32(wb.bn.gamma.b64);
  const bnBeta = decodeBase64Float32(wb.bn.beta.b64);
  const bnMean = decodeBase64Float32(wb.bn.moving_mean.b64);
  const bnVar = decodeBase64Float32(wb.bn.moving_variance.b64);
  const bnScale = new Float32Array(cOut);
  for (let i = 0; i < cOut; i++) {
    bnScale[i] = bnGamma[i] / Math.sqrt(bnVar[i] + wb.bn.epsilon);
  }

  const fwUnits = wb.bigru_fwd.units;
  const fwBias = decodeBase64Float32(wb.bigru_fwd.bias.b64);
  const bwUnits = wb.bigru_bwd.units;
  const bwBias = decodeBase64Float32(wb.bigru_bwd.bias.b64);
  const g2Units = wb.gru2.units;
  const g2Bias = decodeBase64Float32(wb.gru2.bias.b64);

  return {
    mu: Float32Array.from(artifact.scaler_mean),
    sd: Float32Array.from(artifact.scaler_std),
    kSize,
    cIn,
    cOut,
    convKernel: decodeBase64Float32(wb.conv1d.kernel.b64),
    convBias: decodeBase64Float32(wb.conv1d.bias.b64),
    bnMean,
    bnScale,
    bnBeta,
    fwUnits,
    fwKernel: decodeBase64Float32(wb.bigru_fwd.kernel.b64),
    fwRecKernel: decodeBase64Float32(wb.bigru_fwd.recurrent_kernel.b64),
    fwBiasIn: fwBias.subarray(0, fwUnits * 3),
    fwBiasRec: fwBias.subarray(fwUnits * 3, fwUnits * 6),
    bwUnits,
    bwKernel: decodeBase64Float32(wb.bigru_bwd.kernel.b64),
    bwRecKernel: decodeBase64Float32(wb.bigru_bwd.recurrent_kernel.b64),
    bwBiasIn: bwBias.subarray(0, bwUnits * 3),
    bwBiasRec: bwBias.subarray(bwUnits * 3, bwUnits * 6),
    g2Units,
    g2InDim: fwUnits + bwUnits,
    g2Kernel: decodeBase64Float32(wb.gru2.kernel.b64),
    g2RecKernel: decodeBase64Float32(wb.gru2.recurrent_kernel.b64),
    g2BiasIn: g2Bias.subarray(0, g2Units * 3),
    g2BiasRec: g2Bias.subarray(g2Units * 3, g2Units * 6),
    d1Out: wb.dense1.kernel.shape[1],
    d1Kernel: decodeBase64Float32(wb.dense1.kernel.b64),
    d1Bias: decodeBase64Float32(wb.dense1.bias.b64),
    doOut: wb.dense_out.kernel.shape[1],
    doKernel: decodeBase64Float32(wb.dense_out.kernel.b64),
    doBias: decodeBase64Float32(wb.dense_out.bias.b64),
  };
}

function loadBundledStage1Artifact(): Stage1GruWeightsArtifact {
  return require('../../assets/models/stage1_exercise_recognition/stage1_exercise_gru_weights.json') as Stage1GruWeightsArtifact;
}

/**
 * Pure on-device Stage 1 Exercise Recognition Inference Service (`Stage1_GRU` v1.0.0).
 *
 * - Zero native bridge dependency: runs exact Conv1D+BN+BiGRU+GRU+Dense forward pass
 *   on bundled float32 weights (`<= 1e-6` parity vs Keras, ~5 ms on-device).
 * - Works offline on Android, iOS, and Jest without requiring a native APK/IPA rebuild.
 */
export class Stage1ExerciseInferenceService {
  private artifact: Stage1GruWeightsArtifact | null = null;
  private weights: DecodedStage1Weights | null = null;
  private lastError: string | null = null;
  private readonly injectedArtifact?: Stage1GruWeightsArtifact;

  constructor(options?: { artifact?: Stage1GruWeightsArtifact }) {
    this.injectedArtifact = options?.artifact;
  }

  public initialize(): { success: boolean; errorMessage?: string } {
    if (this.weights && this.artifact) {
      return { success: true };
    }
    try {
      const art = this.injectedArtifact ?? loadBundledStage1Artifact();
      this.weights = decodeWeightsArtifact(art);
      this.artifact = art;
      this.lastError = null;
      return { success: true };
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Failed to load Stage 1 exercise recognition weights.';
      this.lastError = msg;
      return { success: false, errorMessage: msg };
    }
  }

  public isReady(): boolean {
    return this.weights !== null;
  }

  public getLastError(): string | null {
    return this.lastError;
  }

  /** Forward pass on standardized (144, 67) Float32Array -> 8 softmax probabilities. */
  public forwardStandardizedFeatures(feat144x67: Float32Array): Float32Array {
    if (!this.weights) {
      const init = this.initialize();
      if (!init.success || !this.weights) {
        throw new Error(init.errorMessage ?? 'Stage 1 weights not initialized.');
      }
    }
    const w = this.weights;
    const T = STAGE1_MODEL_CONFIG.SEQUENCE_LENGTH; // 144
    const stride = 2;
    const outLen = Math.ceil(T / stride); // 72
    const padTotal = Math.max((outLen - 1) * stride + w.kSize - T, 0);
    const padLeft = Math.floor(padTotal / 2);

    // 1. Conv1D(48, k=5, s=2, same, ReLU) + BatchNorm
    const convBnOut = new Float32Array(outLen * w.cOut);
    for (let t = 0; t < outLen; t++) {
      const tStart = t * stride - padLeft;
      const oOff = t * w.cOut;
      for (let co = 0; co < w.cOut; co++) {
        let sum = w.convBias[co];
        for (let k = 0; k < w.kSize; k++) {
          const ti = tStart + k;
          if (ti < 0 || ti >= T) continue;
          const xOff = ti * w.cIn;
          const kBase = (k * w.cIn) * w.cOut + co;
          for (let ci = 0; ci < w.cIn; ci++) {
            sum += feat144x67[xOff + ci] * w.convKernel[kBase + ci * w.cOut];
          }
        }
        const reluVal = sum > 0 ? sum : 0;
        convBnOut[oOff + co] = (reluVal - w.bnMean[co]) * w.bnScale[co] + w.bnBeta[co];
      }
    }

    // 2. Bidirectional GRU(48, return_sequences=True)
    const fw = runGruLayer(
      convBnOut,
      outLen,
      w.cOut,
      w.fwUnits,
      w.fwKernel,
      w.fwRecKernel,
      w.fwBiasIn,
      w.fwBiasRec,
      false,
      true,
    );
    const bw = runGruLayer(
      convBnOut,
      outLen,
      w.cOut,
      w.bwUnits,
      w.bwKernel,
      w.bwRecKernel,
      w.bwBiasIn,
      w.bwBiasRec,
      true,
      true,
    );

    const biOut = new Float32Array(outLen * w.g2InDim);
    for (let t = 0; t < outLen; t++) {
      const dst = t * w.g2InDim;
      biOut.set(fw.subarray(t * w.fwUnits, (t + 1) * w.fwUnits), dst);
      biOut.set(bw.subarray(t * w.bwUnits, (t + 1) * w.bwUnits), dst + w.fwUnits);
    }

    // 3. GRU(32, return_sequences=False)
    const h2 = runGruLayer(
      biOut,
      outLen,
      w.g2InDim,
      w.g2Units,
      w.g2Kernel,
      w.g2RecKernel,
      w.g2BiasIn,
      w.g2BiasRec,
      false,
      false,
    );

    // 4. Dense(32, ReLU)
    const d1 = new Float32Array(w.d1Out);
    for (let j = 0; j < w.d1Out; j++) {
      let s = w.d1Bias[j];
      for (let i = 0; i < w.g2Units; i++) {
        s += h2[i] * w.d1Kernel[i * w.d1Out + j];
      }
      d1[j] = s > 0 ? s : 0;
    }

    // 5. Dense(8, Softmax)
    const logits = new Float32Array(w.doOut);
    let maxLogit = -Infinity;
    for (let j = 0; j < w.doOut; j++) {
      let s = w.doBias[j];
      for (let i = 0; i < w.d1Out; i++) {
        s += d1[i] * w.doKernel[i * w.doOut + j];
      }
      logits[j] = s;
      if (s > maxLogit) maxLogit = s;
    }

    const probs = new Float32Array(w.doOut);
    let sumExp = 0;
    for (let j = 0; j < w.doOut; j++) {
      const e = Math.exp(logits[j] - maxLogit);
      probs[j] = e;
      sumExp += e;
    }
    for (let j = 0; j < w.doOut; j++) {
      probs[j] /= sumExp;
    }
    return probs;
  }

  /** Predict exercise identity from a flat (L, 17, 3) Float32Array of valid pose frames. */
  public predictFromXyzSequence(
    validXyzFlat: Float32Array,
    validFrameCount: number,
    options?: { confidenceThreshold?: number },
  ): Stage1PredictionResult {
    const threshold =
      options?.confidenceThreshold ?? STAGE1_MODEL_CONFIG.CONFIDENCE_THRESHOLD;
    const startMs = Date.now();

    if (validFrameCount < 2 || validXyzFlat.length < validFrameCount * 51) {
      return {
        success: false,
        predictedExercise: 'Unknown',
        topCandidateExercise: null,
        classId: null,
        appExerciseId: null,
        topCandidateAppExerciseId: null,
        displayNameEn: null,
        displayNameUr: null,
        confidence: null,
        confidenceThreshold: threshold,
        isConfident: false,
        stage2Target: null,
        probabilities: null,
        allProbabilities: null,
        validFrameCount,
        latencyMs: null,
        modelVersion: STAGE1_MODEL_CONFIG.MODEL_VERSION,
        errorMessage: 'At least 2 valid pose frames are required for Stage 1 inference.',
      };
    }

    if (!this.weights) {
      const init = this.initialize();
      if (!init.success || !this.weights) {
        return {
          success: false,
          predictedExercise: 'Unknown',
          topCandidateExercise: null,
          classId: null,
          appExerciseId: null,
          topCandidateAppExerciseId: null,
          displayNameEn: null,
          displayNameUr: null,
          confidence: null,
          confidenceThreshold: threshold,
          isConfident: false,
          stage2Target: null,
          probabilities: null,
          allProbabilities: null,
          validFrameCount,
          latencyMs: null,
          modelVersion: STAGE1_MODEL_CONFIG.MODEL_VERSION,
          errorMessage: init.errorMessage ?? 'Stage 1 weights unavailable.',
        };
      }
    }

    try {
      const xyz144 = resampleSequenceUniform144(validXyzFlat, validFrameCount);
      const normXyz = normalizeStage1TorsoScale(xyz144);
      const rawFeat = buildStage1Features(normXyz);

      // Standardize using exact training mean/std
      const { mu, sd } = this.weights;
      const D = STAGE1_MODEL_CONFIG.FEATURE_DIM;
      const stdFeat = new Float32Array(rawFeat.length);
      for (let t = 0; t < STAGE1_MODEL_CONFIG.SEQUENCE_LENGTH; t++) {
        const off = t * D;
        for (let c = 0; c < D; c++) {
          stdFeat[off + c] = (rawFeat[off + c] - mu[c]) / sd[c];
        }
      }

      const probs = this.forwardStandardizedFeatures(stdFeat);
      const latencyMs = Date.now() - startMs;

      let topIdx = 0;
      let topConf = probs[0];
      for (let i = 1; i < probs.length; i++) {
        if (probs[i] > topConf) {
          topConf = probs[i];
          topIdx = i;
        }
      }

      const mapping = getStage1ExerciseByClassId(topIdx);
      if (!mapping) {
        throw new Error(`Invalid Stage 1 class index ${topIdx}.`);
      }

      const isConfident = topConf >= threshold;
      const allProbs = {} as Record<Stage1ExerciseKey, number>;
      for (let i = 0; i < probs.length; i++) {
        const m = getStage1ExerciseByClassId(i);
        if (m) {
          allProbs[m.exerciseKey] = probs[i];
        }
      }

      return {
        success: true,
        predictedExercise: isConfident ? mapping.exerciseKey : 'Unknown',
        topCandidateExercise: mapping.exerciseKey,
        classId: topIdx,
        appExerciseId: isConfident ? mapping.appExerciseId : null,
        topCandidateAppExerciseId: mapping.appExerciseId,
        displayNameEn: isConfident ? mapping.displayNameEn : null,
        displayNameUr: isConfident ? mapping.displayNameUr : null,
        confidence: topConf,
        confidenceThreshold: threshold,
        isConfident,
        stage2Target: isConfident ? mapping.stage2Target : null,
        probabilities: Array.from(probs),
        allProbabilities: allProbs,
        validFrameCount,
        latencyMs,
        modelVersion: STAGE1_MODEL_CONFIG.MODEL_VERSION,
      };
    } catch (err) {
      return {
        success: false,
        predictedExercise: 'Unknown',
        topCandidateExercise: null,
        classId: null,
        appExerciseId: null,
        topCandidateAppExerciseId: null,
        displayNameEn: null,
        displayNameUr: null,
        confidence: null,
        confidenceThreshold: threshold,
        isConfident: false,
        stage2Target: null,
        probabilities: null,
        allProbabilities: null,
        validFrameCount,
        latencyMs: Date.now() - startMs,
        modelVersion: STAGE1_MODEL_CONFIG.MODEL_VERSION,
        errorMessage:
          err instanceof Error ? err.message : 'Stage 1 inference error.',
      };
    }
  }

  /** Predict directly from live RehabIQ NormalizedPoseFrame[] window. */
  public predictFromPoseFrames(
    frames: NormalizedPoseFrame[],
    options?: { confidenceThreshold?: number },
  ): Stage1PredictionResult {
    const { xyzFlat, validCount } = extractValidXyzFromPoseFrames(frames);
    return this.predictFromXyzSequence(xyzFlat, validCount, options);
  }
}

/**
 * Consecutive-window stability tracker for both:
 * 1) Assigned-Exercise Verification Guard (in LiveExerciseTrackingScreen)
 * 2) Auto-Detect Exercise Mode (respecting physiotherapist unlocked exercises)
 */
export class Stage1StabilityTracker {
  private lastConfidentKey: Stage1ExerciseKey | null = null;
  private consecutiveCount = 0;
  private readonly requiredConsecutive: number;

  constructor(
    requiredConsecutive: number = STAGE1_MODEL_CONFIG.MIN_CONSECUTIVE_WINDOWS,
  ) {
    this.requiredConsecutive = requiredConsecutive;
  }

  public reset(): void {
    this.lastConfidentKey = null;
    this.consecutiveCount = 0;
  }

  public evaluateForAssignedExercise(
    prediction: Stage1PredictionResult,
    assignedAppExerciseId: number,
  ): Stage1StabilitySnapshot {
    const assignedMapping = getStage1ExerciseByAppId(assignedAppExerciseId);
    if (!assignedMapping) {
      return {
        verdict: 'unsupported',
        rawPrediction: prediction,
        confirmedExerciseKey: null,
        confirmedAppExerciseId: null,
        confirmedDisplayNameEn: null,
        confirmedDisplayNameUr: null,
        confirmedConfidence: null,
        consecutiveMatches: 0,
        requiredConsecutive: this.requiredConsecutive,
      };
    }

    if (!prediction.success) {
      return {
        verdict: 'error',
        rawPrediction: prediction,
        confirmedExerciseKey: null,
        confirmedAppExerciseId: null,
        confirmedDisplayNameEn: null,
        confirmedDisplayNameUr: null,
        confirmedConfidence: null,
        consecutiveMatches: 0,
        requiredConsecutive: this.requiredConsecutive,
      };
    }

    if (!prediction.isConfident || prediction.predictedExercise === 'Unknown') {
      this.reset();
      return {
        verdict: 'scanning',
        rawPrediction: prediction,
        confirmedExerciseKey: null,
        confirmedAppExerciseId: null,
        confirmedDisplayNameEn: null,
        confirmedDisplayNameUr: null,
        confirmedConfidence: null,
        consecutiveMatches: 0,
        requiredConsecutive: this.requiredConsecutive,
      };
    }

    const predKey = prediction.predictedExercise;
    if (this.lastConfidentKey === predKey) {
      this.consecutiveCount += 1;
    } else {
      this.lastConfidentKey = predKey;
      this.consecutiveCount = 1;
    }

    const isStable = this.consecutiveCount >= this.requiredConsecutive;
    if (!isStable) {
      return {
        verdict: 'scanning',
        rawPrediction: prediction,
        confirmedExerciseKey: null,
        confirmedAppExerciseId: null,
        confirmedDisplayNameEn: null,
        confirmedDisplayNameUr: null,
        confirmedConfidence: prediction.confidence,
        consecutiveMatches: this.consecutiveCount,
        requiredConsecutive: this.requiredConsecutive,
      };
    }

    const isMatch = prediction.appExerciseId === assignedAppExerciseId;
    return {
      verdict: isMatch ? 'verified' : 'mismatch',
      rawPrediction: prediction,
      confirmedExerciseKey: predKey,
      confirmedAppExerciseId: prediction.appExerciseId,
      confirmedDisplayNameEn: prediction.displayNameEn,
      confirmedDisplayNameUr: prediction.displayNameUr,
      confirmedConfidence: prediction.confidence,
      consecutiveMatches: this.consecutiveCount,
      requiredConsecutive: this.requiredConsecutive,
    };
  }

  public evaluateForAutoDetect(
    prediction: Stage1PredictionResult,
    unlockedAppExerciseIds: ReadonlySet<number>,
  ): Stage1StabilitySnapshot {
    if (!prediction.success) {
      return {
        verdict: 'error',
        rawPrediction: prediction,
        confirmedExerciseKey: null,
        confirmedAppExerciseId: null,
        confirmedDisplayNameEn: null,
        confirmedDisplayNameUr: null,
        confirmedConfidence: null,
        consecutiveMatches: 0,
        requiredConsecutive: this.requiredConsecutive,
      };
    }

    if (
      !prediction.isConfident ||
      prediction.predictedExercise === 'Unknown' ||
      prediction.appExerciseId === null
    ) {
      this.reset();
      return {
        verdict: 'scanning',
        rawPrediction: prediction,
        confirmedExerciseKey: null,
        confirmedAppExerciseId: null,
        confirmedDisplayNameEn: null,
        confirmedDisplayNameUr: null,
        confirmedConfidence: null,
        consecutiveMatches: 0,
        requiredConsecutive: this.requiredConsecutive,
      };
    }

    const predKey = prediction.predictedExercise;
    if (this.lastConfidentKey === predKey) {
      this.consecutiveCount += 1;
    } else {
      this.lastConfidentKey = predKey;
      this.consecutiveCount = 1;
    }

    if (this.consecutiveCount < this.requiredConsecutive) {
      return {
        verdict: 'scanning',
        rawPrediction: prediction,
        confirmedExerciseKey: null,
        confirmedAppExerciseId: null,
        confirmedDisplayNameEn: null,
        confirmedDisplayNameUr: null,
        confirmedConfidence: prediction.confidence,
        consecutiveMatches: this.consecutiveCount,
        requiredConsecutive: this.requiredConsecutive,
      };
    }

    const isUnlocked = unlockedAppExerciseIds.has(prediction.appExerciseId);
    return {
      verdict: isUnlocked ? 'detected_unlocked' : 'detected_locked',
      rawPrediction: prediction,
      confirmedExerciseKey: predKey,
      confirmedAppExerciseId: prediction.appExerciseId,
      confirmedDisplayNameEn: prediction.displayNameEn,
      confirmedDisplayNameUr: prediction.displayNameUr,
      confirmedConfidence: prediction.confidence,
      consecutiveMatches: this.consecutiveCount,
      requiredConsecutive: this.requiredConsecutive,
    };
  }
}

export const stage1ExerciseInferenceService =
  new Stage1ExerciseInferenceService();
