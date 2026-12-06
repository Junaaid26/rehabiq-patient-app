/**
 * RehabIQ Stage 1 Exercise Recognition Model Configuration (Stage1_GRU v1.0.0)
 *
 * Harmonized 8-class exercise recognizer trained on 67 independent participants
 * (MobiPhysio 5 classes + REHAB24-6 3 classes = 2,150 sequences; 97.54% test acc,
 * 0.9678 macro F1). Maps each Stage 1 class cleanly to RehabIQ's FIXED_12_EXERCISES
 * `appExerciseId` and Stage 2 evaluator target.
 */

export type Stage1ExerciseKey =
  | 'Forward_Lunge'
  | 'Hip_Flexion'
  | 'Leg_Abduction'
  | 'Lumbar_Flexion'
  | 'Shoulder_Abduction'
  | 'Shoulder_Circumduction'
  | 'Shoulder_External_Rotation'
  | 'Squat';

export type Stage2RoutingTarget = 'rehab24_6_v1' | 'mobiphysio_v2';

export interface Stage1ExerciseMapping {
  classId: number;
  exerciseKey: Stage1ExerciseKey;
  appExerciseId: number;
  displayNameEn: string;
  displayNameUr: string;
  stage2Target: Stage2RoutingTarget;
  sourceDataset: 'MobiPhysio' | 'REHAB24-6';
}

export const STAGE1_EXERCISE_MAPPINGS: readonly Stage1ExerciseMapping[] = [
  {
    classId: 0,
    exerciseKey: 'Forward_Lunge',
    appExerciseId: 9,
    displayNameEn: 'Forward Lunge',
    displayNameUr: 'فارورڈ لنج',
    stage2Target: 'rehab24_6_v1',
    sourceDataset: 'REHAB24-6',
  },
  {
    classId: 1,
    exerciseKey: 'Hip_Flexion',
    appExerciseId: 5,
    displayNameEn: 'Hip Flexion',
    displayNameUr: 'ہپ فلیکشن',
    stage2Target: 'mobiphysio_v2',
    sourceDataset: 'MobiPhysio',
  },
  {
    classId: 2,
    exerciseKey: 'Leg_Abduction',
    appExerciseId: 6,
    displayNameEn: 'Leg Abduction',
    displayNameUr: 'لیگ ایبڈکشن',
    stage2Target: 'rehab24_6_v1',
    sourceDataset: 'REHAB24-6',
  },
  {
    classId: 3,
    exerciseKey: 'Lumbar_Flexion',
    appExerciseId: 10,
    displayNameEn: 'Lumbar Flexion',
    displayNameUr: 'لمبر فلیکشن',
    stage2Target: 'mobiphysio_v2',
    sourceDataset: 'MobiPhysio',
  },
  {
    classId: 4,
    exerciseKey: 'Shoulder_Abduction',
    appExerciseId: 1,
    displayNameEn: 'Shoulder Abduction',
    displayNameUr: 'شولڈر ایبڈکشن',
    stage2Target: 'mobiphysio_v2',
    sourceDataset: 'MobiPhysio',
  },
  {
    classId: 5,
    exerciseKey: 'Shoulder_Circumduction',
    appExerciseId: 3,
    displayNameEn: 'Shoulder Circumduction',
    displayNameUr: 'شولڈر سرکمڈکشن',
    stage2Target: 'mobiphysio_v2',
    sourceDataset: 'MobiPhysio',
  },
  {
    classId: 6,
    exerciseKey: 'Shoulder_External_Rotation',
    appExerciseId: 2,
    displayNameEn: 'Shoulder External Rotation',
    displayNameUr: 'شولڈر ایکسٹرنل روٹیشن',
    stage2Target: 'mobiphysio_v2',
    sourceDataset: 'MobiPhysio',
  },
  {
    classId: 7,
    exerciseKey: 'Squat',
    appExerciseId: 7,
    displayNameEn: 'Squat',
    displayNameUr: 'اسکواٹ',
    stage2Target: 'rehab24_6_v1',
    sourceDataset: 'REHAB24-6',
  },
] as const;

export const STAGE1_MODEL_CONFIG = {
  MODEL_NAME: 'RehabIQ Stage 1 Exercise Recognition (Stage1_GRU)',
  MODEL_VERSION: '1.0.0',
  SEQUENCE_LENGTH: 144,
  NUM_JOINTS: 17,
  FEATURE_DIM: 67,
  NUM_CLASSES: 8,
  /** Confidence threshold required to accept a recognized exercise (rejects idle / unsupported). */
  CONFIDENCE_THRESHOLD: 0.75,
  /** Number of consecutive agreeing inference windows required before confirming or flagging mismatch. */
  MIN_CONSECUTIVE_WINDOWS: 2,
  /** Minimum valid live pose frames (~3-4s at 15fps) before first Stage 1 inference. */
  MIN_LIVE_FRAMES: 45,
  /** Maximum rolling window buffer (~6s at 25fps) resampled uniformly to 144 frames. */
  MAX_BUFFER_FRAMES: 144,
  /** Minimum frame stride between consecutive Stage 1 evaluations to keep CPU overhead negligible. */
  INFERENCE_STRIDE_FRAMES: 20,
} as const;

export function getStage1ExerciseByClassId(
  classId: number,
): Stage1ExerciseMapping | null {
  return STAGE1_EXERCISE_MAPPINGS.find(m => m.classId === classId) ?? null;
}

export function getStage1ExerciseByKey(
  key: string,
): Stage1ExerciseMapping | null {
  return STAGE1_EXERCISE_MAPPINGS.find(m => m.exerciseKey === key) ?? null;
}

export function getStage1ExerciseByAppId(
  appExerciseId: number,
): Stage1ExerciseMapping | null {
  return (
    STAGE1_EXERCISE_MAPPINGS.find(m => m.appExerciseId === appExerciseId) ??
    null
  );
}

export function isStage1SupportedAppExercise(appExerciseId: number): boolean {
  return getStage1ExerciseByAppId(appExerciseId) !== null;
}
