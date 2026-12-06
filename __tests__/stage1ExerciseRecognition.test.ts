import {
  decodeBase64Float32,
  Stage1ExerciseInferenceService,
  Stage1PredictionResult,
  Stage1StabilityTracker,
} from '../src/services/ai/stage1ExerciseInferenceService';
import {
  getStage1ExerciseByAppId,
  isStage1SupportedAppExercise,
  STAGE1_EXERCISE_MAPPINGS,
  STAGE1_MODEL_CONFIG,
} from '../src/services/ai/stage1ExerciseModelConfig';

const parityFixtures = require('../src/assets/models/stage1_exercise_recognition/Stage1_Exercise_Parity_Fixtures.json') as {
  model_version: string;
  keras_vs_numpy_max_abs_diff: number;
  fixtures: Array<{
    fixture_id: string;
    source_dataset: string;
    true_exercise: string;
    expected_predicted_exercise: string;
    expected_class_id: number;
    expected_app_exercise_id: number;
    expected_confidence: number;
    expected_stage2_target: string;
    expected_probabilities: number[];
    pose_xyz_shape: [number, number, number];
    pose_xyz_b64: string;
  }>;
};

describe('Stage 1 Exercise Recognition (Stage1_GRU v1.0.0)', () => {
  const service = new Stage1ExerciseInferenceService();

  beforeAll(() => {
    const init = service.initialize();
    expect(init.success).toBe(true);
    expect(service.isReady()).toBe(true);
  });

  it('maps all 8 harmonized classes cleanly to FIXED_12_EXERCISES IDs and rejects the 4 unsupported exercises', () => {
    expect(STAGE1_EXERCISE_MAPPINGS).toHaveLength(8);
    expect(getStage1ExerciseByAppId(1)?.exerciseKey).toBe('Shoulder_Abduction');
    expect(getStage1ExerciseByAppId(2)?.exerciseKey).toBe('Shoulder_External_Rotation');
    expect(getStage1ExerciseByAppId(3)?.exerciseKey).toBe('Shoulder_Circumduction');
    expect(getStage1ExerciseByAppId(5)?.exerciseKey).toBe('Hip_Flexion');
    expect(getStage1ExerciseByAppId(6)?.exerciseKey).toBe('Leg_Abduction');
    expect(getStage1ExerciseByAppId(7)?.exerciseKey).toBe('Squat');
    expect(getStage1ExerciseByAppId(9)?.exerciseKey).toBe('Forward_Lunge');
    expect(getStage1ExerciseByAppId(10)?.exerciseKey).toBe('Lumbar_Flexion');

    // Unsupported RehabIQ exercises (KIMORE / UCO)
    expect(isStage1SupportedAppExercise(4)).toBe(false);
    expect(isStage1SupportedAppExercise(8)).toBe(false);
    expect(isStage1SupportedAppExercise(11)).toBe(false);
    expect(isStage1SupportedAppExercise(12)).toBe(false);
  });

  it('matches Python/Keras reference probabilities within <= 1e-4 across all 8 real unseen-participant exercises', () => {
    expect(parityFixtures.fixtures).toHaveLength(8);

    let globalMaxDiff = 0;
    for (const fx of parityFixtures.fixtures) {
      const xyzFlat = decodeBase64Float32(fx.pose_xyz_b64);
      const frameCount = fx.pose_xyz_shape[0];
      const pred = service.predictFromXyzSequence(xyzFlat, frameCount, {
        confidenceThreshold: STAGE1_MODEL_CONFIG.CONFIDENCE_THRESHOLD,
      });

      expect(pred.success).toBe(true);
      expect(pred.isConfident).toBe(true);
      expect(pred.predictedExercise).toBe(fx.true_exercise);
      expect(pred.classId).toBe(fx.expected_class_id);
      expect(pred.appExerciseId).toBe(fx.expected_app_exercise_id);
      const expectedTarget =
        fx.source_dataset === 'REHAB24-6' ? 'rehab24_6_v1' : 'mobiphysio_v2';
      expect(pred.stage2Target).toBe(expectedTarget);
      expect(pred.probabilities).not.toBeNull();

      for (let i = 0; i < 8; i++) {
        const diff = Math.abs(
          (pred.probabilities?.[i] ?? 0) - fx.expected_probabilities[i],
        );
        if (diff > globalMaxDiff) {
          globalMaxDiff = diff;
        }
        expect(diff).toBeLessThan(1e-4);
      }
    }

    expect(globalMaxDiff).toBeLessThan(1e-4);
  });

  it('enforces confidence threshold >= 0.75 and gates low-confidence predictions as Unknown', () => {
    const fx = parityFixtures.fixtures[0];
    const xyzFlat = decodeBase64Float32(fx.pose_xyz_b64);
    const pred = service.predictFromXyzSequence(xyzFlat, fx.pose_xyz_shape[0], {
      confidenceThreshold: 0.99999,
    });
    expect(pred.success).toBe(true);
    expect(pred.isConfident).toBe(false);
    expect(pred.predictedExercise).toBe('Unknown');
    expect(pred.appExerciseId).toBeNull();
    expect(pred.stage2Target).toBeNull();
  });

  it('requires 2 consecutive windows for Verification Guard (verified vs mismatch) and skips unsupported exercises', () => {
    const tracker = new Stage1StabilityTracker(2);
    const squatPred: Stage1PredictionResult = {
      success: true,
      predictedExercise: 'Squat',
      topCandidateExercise: 'Squat',
      classId: 7,
      appExerciseId: 7,
      topCandidateAppExerciseId: 7,
      displayNameEn: 'Squat',
      displayNameUr: 'اسکواٹ',
      confidence: 0.98,
      confidenceThreshold: 0.75,
      isConfident: true,
      stage2Target: 'rehab24_6_v1',
      probabilities: null,
      allProbabilities: null,
      validFrameCount: 96,
      latencyMs: 5,
      modelVersion: '1.0.0',
    };

    // Unsupported exercise (#4 Arm Raising)
    expect(tracker.evaluateForAssignedExercise(squatPred, 4).verdict).toBe(
      'unsupported',
    );

    // 1st window matching Squat (#7): still scanning
    const w1 = tracker.evaluateForAssignedExercise(squatPred, 7);
    expect(w1.verdict).toBe('scanning');
    expect(w1.consecutiveMatches).toBe(1);

    // 2nd consecutive window matching Squat (#7): verified!
    const w2 = tracker.evaluateForAssignedExercise(squatPred, 7);
    expect(w2.verdict).toBe('verified');
    expect(w2.confirmedAppExerciseId).toBe(7);

    // Patient accidentally performs Squat (#7) while assigned Leg Abduction (#6)
    tracker.reset();
    expect(tracker.evaluateForAssignedExercise(squatPred, 6).verdict).toBe(
      'scanning',
    );
    const mismatch = tracker.evaluateForAssignedExercise(squatPred, 6);
    expect(mismatch.verdict).toBe('mismatch');
    expect(mismatch.confirmedAppExerciseId).toBe(7);
  });

  it('Auto-Detect mode strictly enforces physiotherapist unlocked vs locked exercises', () => {
    const tracker = new Stage1StabilityTracker(2);
    const unlockedSet = new Set<number>([1, 6, 7]); // Shoulder Abduction, Leg Abduction, Squat unlocked

    const squatPred: Stage1PredictionResult = {
      success: true,
      predictedExercise: 'Squat',
      topCandidateExercise: 'Squat',
      classId: 7,
      appExerciseId: 7,
      topCandidateAppExerciseId: 7,
      displayNameEn: 'Squat',
      displayNameUr: 'اسکواٹ',
      confidence: 0.99,
      confidenceThreshold: 0.75,
      isConfident: true,
      stage2Target: 'rehab24_6_v1',
      probabilities: null,
      allProbabilities: null,
      validFrameCount: 96,
      latencyMs: 4,
      modelVersion: '1.0.0',
    };

    expect(tracker.evaluateForAutoDetect(squatPred, unlockedSet).verdict).toBe(
      'scanning',
    );
    const unlockedRes = tracker.evaluateForAutoDetect(squatPred, unlockedSet);
    expect(unlockedRes.verdict).toBe('detected_unlocked');
    expect(unlockedRes.confirmedAppExerciseId).toBe(7);

    // Forward Lunge (#9) is NOT in unlockedSet -> must block Stage 2 with detected_locked
    const lungePred: Stage1PredictionResult = {
      ...squatPred,
      predictedExercise: 'Forward_Lunge',
      topCandidateExercise: 'Forward_Lunge',
      classId: 0,
      appExerciseId: 9,
      topCandidateAppExerciseId: 9,
      displayNameEn: 'Forward Lunge',
      displayNameUr: 'فارورڈ لنج',
    };
    expect(tracker.evaluateForAutoDetect(lungePred, unlockedSet).verdict).toBe(
      'scanning',
    );
    const lockedRes = tracker.evaluateForAutoDetect(lungePred, unlockedSet);
    expect(lockedRes.verdict).toBe('detected_locked');
    expect(lockedRes.confirmedAppExerciseId).toBe(9);
  });
});
