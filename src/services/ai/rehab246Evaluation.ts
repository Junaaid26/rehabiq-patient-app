import {
  Joint17Name,
  MovementRuleViolation,
  NormalizedPoseFrame,
  SupportedLanguage,
} from '../../types';
import { FilteredJointOutput } from '../../utils/oneEuroFilter';
import { computeOutwardLegAbductionDeg } from '../exerciseAnalysis/legAbductionAnalyzer';
import { isExerciseSupportedByRehab246Model } from './rehab246ModelConfig';

/**
 * Minimum validated form score (inclusive, 90-100%) required for a REHAB24-6
 * repetition (Ex4 Leg Abduction #6, Ex6 Squat #7, Ex5 Forward Lunge #9) to be accepted.
 */
export const REHAB246_MIN_ACCEPTANCE_FORM_SCORE = 90;
export const REHAB246_MAX_FORM_SCORE = 100;
export const REHAB246_DEFAULT_TRACKING_GRACE_FRAMES = 18; // ~600ms at 30 FPS

export type Rehab246RepPhase =
  | 'IDLE'
  | 'READY'
  | 'MOVEMENT_STARTED'
  | 'TARGET_REACHED'
  | 'RETURNING'
  | 'COMPLETED';

export type Rehab246AttemptDecision =
  | 'PENDING'
  | 'ACCEPTED'
  | 'REJECTED'
  | 'INCOMPLETE';

export interface Rehab246ExerciseThresholds {
  exerciseId: 6 | 7 | 9;
  exerciseName: string;
  targetAngleDeg: number;
  /** Maximum excursion angle considered a clean starting/rest posture. */
  restMaxDeg: number;
  /** Excursion angle required to transition READY -> MOVEMENT_STARTED (includes hysteresis). */
  movementStartDeg: number;
  /** Minimum peak excursion for an aborted/short cycle to count as a rejected attempt vs noise. */
  meaningfulAttemptMinDeg: number;
  /** Minimum excursion to confirm target ROM achievement (therapist target minus clinical tolerance). */
  targetAchievementDeg: number;
  /** Maximum recommended safe angle (deg) before over-abduction/compensation risk. */
  maxAcceptableAngleDeg?: number;
  /** Excursion angle at or below which return to starting range is confirmed. */
  returnConfirmDeg: number;
  /** Minimum drop from peak (deg) to confirm RETURNING phase has started. */
  returnDropDeg: number;
  /** Minimum cycle duration (ms) to reject single-frame spikes. */
  minCycleDurationMs: number;
  /** Consecutive-frame tolerance for brief tracking/framing interruptions before aborting cycle. */
  trackingGraceFrames: number;
}

/**
 * Returns exercise-specific FSM thresholds derived directly from the physiotherapist's
 * prescribed `targetAngleDeg` (never replaces therapist prescriptions with hardcoded targets).
 *
 * Includes explicit hysteresis between `restMaxDeg` and `movementStartDeg` so standing-still
 * landmark jitter (e.g. 19°-20° in side-view Squat/Lunge or 11°-13° in Leg Abduction) NEVER
 * spawns false `INCOMPLETE_ROM` retries.
 */
export function getRehab246ExerciseThresholds(
  exerciseId: number,
  therapistTargetDeg: number,
  graceFramesOverride?: number,
): Rehab246ExerciseThresholds {
  const safeTarget = Math.max(15, Math.round(therapistTargetDeg));
  const grace = Math.max(
    1,
    graceFramesOverride ?? REHAB246_DEFAULT_TRACKING_GRACE_FRAMES,
  );

  if (exerciseId === 6) {
    // Standing Hip Abduction (Ex4): calibrated dynamically around the therapist-configured target
    // (achievable for patients with limited mobility while still rejecting shallow/partial lifts).
    const restMaxDeg = Math.min(14, Math.max(4, Math.round(safeTarget * 0.24)));
    const movementStartDeg = Math.min(
      Math.max(restMaxDeg + 2, safeTarget - 3),
      Math.max(restMaxDeg + 5, Math.round(safeTarget * 0.34)),
    );
    const targetAchievementDeg = Math.min(
      safeTarget,
      Math.max(movementStartDeg + 2, Math.round(safeTarget * 0.84)),
    );
    const maxAcceptableAngleDeg = Math.min(75, Math.max(safeTarget + 10, Math.round(safeTarget * 1.3)));
    return {
      exerciseId: 6,
      exerciseName: 'Standing Hip Abduction',
      targetAngleDeg: safeTarget,
      restMaxDeg,
      movementStartDeg,
      meaningfulAttemptMinDeg: Math.min(targetAchievementDeg, Math.max(movementStartDeg + 4, Math.round(safeTarget * 0.48))),
      targetAchievementDeg,
      maxAcceptableAngleDeg,
      returnConfirmDeg: Math.min(movementStartDeg - 1, Math.min(15, restMaxDeg + 2)),
      returnDropDeg: Math.min(8, Math.max(3, Math.round(safeTarget * 0.16))),
      minCycleDurationMs: 250,
      trackingGraceFrames: grace,
    };
  }

  if (exerciseId === 7) {
    // Squat (Ex6): e.g. therapist target 90° (or reduced target down to 30°)
    const restMaxDeg = Math.min(20, Math.max(6, Math.round(safeTarget * 0.20)));
    const movementStartDeg = Math.min(
      Math.max(restMaxDeg + 4, safeTarget - 6),
      Math.max(restMaxDeg + 10, Math.round(safeTarget * 0.31)),
    );
    const targetAchievementDeg = Math.min(
      safeTarget,
      Math.max(movementStartDeg + 5, Math.round(safeTarget * 0.88)),
    );
    return {
      exerciseId: 7,
      exerciseName: 'Squat',
      targetAngleDeg: safeTarget,
      restMaxDeg,
      movementStartDeg,
      meaningfulAttemptMinDeg: Math.min(targetAchievementDeg, Math.max(movementStartDeg + 6, Math.round(safeTarget * 0.42))),
      targetAchievementDeg,
      returnConfirmDeg: Math.min(movementStartDeg - 2, Math.min(24, restMaxDeg + 4)),
      returnDropDeg: Math.min(12, Math.max(5, Math.round(safeTarget * 0.14))),
      minCycleDurationMs: 250,
      trackingGraceFrames: grace,
    };
  }

  // Forward Lunge (Ex5, exerciseId === 9): e.g. therapist target 95° (or reduced target down to 30°)
  const restMaxDeg = Math.min(22, Math.max(6, Math.round(safeTarget * 0.21)));
  const movementStartDeg = Math.min(
    Math.max(restMaxDeg + 4, safeTarget - 6),
    Math.max(restMaxDeg + 10, Math.round(safeTarget * 0.32)),
  );
  const targetAchievementDeg = Math.min(
    safeTarget,
    Math.max(movementStartDeg + 5, Math.round(safeTarget * 0.85)),
  );
  return {
    exerciseId: 9,
    exerciseName: 'Forward Lunge',
    targetAngleDeg: safeTarget,
    restMaxDeg,
    movementStartDeg,
    meaningfulAttemptMinDeg: Math.min(targetAchievementDeg, Math.max(movementStartDeg + 6, Math.round(safeTarget * 0.42))),
    targetAchievementDeg,
    returnConfirmDeg: Math.min(movementStartDeg - 2, Math.min(26, restMaxDeg + 4)),
    returnDropDeg: Math.min(12, Math.max(5, Math.round(safeTarget * 0.14))),
    minCycleDurationMs: 250,
    trackingGraceFrames: grace,
  };
}

/**
 * Authoritative state snapshot of the REHAB24-6 repetition state machine.
 * Single source of truth for counter decisions, synchronization, and debug HUD.
 */
export interface Rehab246RepTracker {
  nextAttemptSeq: number;
  activeAttemptId: number | null;
  lastTerminalAttemptId: number | null;
  phase: Rehab246RepPhase;
  startAngleDeg: number;
  peakAngleDeg: number;
  currentAngleDeg: number;
  targetAngleDeg: number;
  targetReached: boolean;
  returnDetected: boolean;
  cycleCompleted: boolean;
  trackingGraceCount: number;
  trackingGraceLimit: number;
  trackingQuality: string;
  activeLockedSide: 'left' | 'right' | 'bilateral' | null;
  /** Current interior bent-knee angle (hip–knee–ankle) for Forward Lunge (180° straight -> ~90° bent). */
  selectedKneeAngleDeg?: number;
  /** Minimum interior bent-knee angle reached during the active repetition cycle. */
  minKneeAngleDeg?: number;
  /** Sustained-frame counts per violation code to prevent single-frame jitter poisoning. */
  violationStreakByCode: Record<string, number>;
  /** Last completed attempt's terminal decision & diagnostics (persisted until next attempt starts/completes). */
  lastDecision: Rehab246AttemptDecision;
  lastDecisionAttemptId: number | null;
  lastDecisionFormScore: number | null;
  lastRejectionCode: string;
  lastRejectionReason: string;
  lastPeakAngleDeg: number;
  lastMinKneeAngleDeg?: number;
  lastTargetReached: boolean;
  lastReturnDetected: boolean;
  lastCycleCompleted: boolean;
}

export function createInitialRehab246RepTracker(
  targetAngleDeg: number = 90,
  trackingGraceLimit: number = REHAB246_DEFAULT_TRACKING_GRACE_FRAMES,
): Rehab246RepTracker {
  return {
    nextAttemptSeq: 1,
    activeAttemptId: null,
    lastTerminalAttemptId: null,
    phase: 'IDLE',
    startAngleDeg: 0,
    peakAngleDeg: 0,
    currentAngleDeg: 0,
    targetAngleDeg,
    targetReached: false,
    returnDetected: false,
    cycleCompleted: false,
    trackingGraceCount: 0,
    trackingGraceLimit,
    trackingQuality: 'READY',
    activeLockedSide: null,
    selectedKneeAngleDeg: 180,
    minKneeAngleDeg: 180,
    violationStreakByCode: {},
    lastDecision: 'PENDING',
    lastDecisionAttemptId: null,
    lastDecisionFormScore: null,
    lastRejectionCode: 'NONE',
    lastRejectionReason: 'NONE',
    lastPeakAngleDeg: 0,
    lastMinKneeAngleDeg: 180,
    lastTargetReached: false,
    lastReturnDetected: false,
    lastCycleCompleted: false,
  };
}

/**
 * Explicit 5-stage decision pipeline separating movement completion from form scoring:
 *   A. Complete movement cycle detected (`cycleCompleted`)
 *   B. Exercise-specific target ROM reached (`targetReached`)
 *   C. Required landmarks reliable throughout cycle (`landmarksReliable`)
 *   D. Exercise-specific form & safety rules passed (`violations.length === 0`)
 *   E. Validated form score >= 90% (`90-100%`)
 */
export interface Rehab246DecisionPipelineResult {
  decision: 'ACCEPTED' | 'REJECTED';
  cycleCompleted: boolean;
  targetReached: boolean;
  landmarksReliable: boolean;
  formPassed: boolean;
  meetsMinScore: boolean;
  formScore: number;
  rejectionCode: string;
  rejectionReasonEn: string;
  rejectionReasonUr: string;
}

export function evaluateRehab246AttemptDecision(params: {
  exerciseId: number;
  cycleCompleted: boolean;
  targetReached: boolean;
  landmarksReliable: boolean;
  peakAngleDeg: number;
  targetAngleDeg: number;
  postureStats: Rehab246CyclePostureStats;
  violations: readonly MovementRuleViolation[];
  directionReversals: number;
  formScoreOverride?: number;
}): Rehab246DecisionPipelineResult {
  const computedScore =
    typeof params.formScoreOverride === 'number'
      ? clamp(Math.round(params.formScoreOverride), 0, REHAB246_MAX_FORM_SCORE)
      : computeRehab246RepetitionFormScore({
          exerciseId: params.exerciseId,
          peakAngleDeg: params.peakAngleDeg,
          targetAngleDeg: params.targetAngleDeg,
          postureStats: params.postureStats,
          violations: params.violations,
          validPeakObserved: params.targetReached,
          directionReversals: params.directionReversals,
        });

  const formPassed = params.violations.length === 0;
  const meetsMinScore =
    Number.isFinite(computedScore) &&
    computedScore >= REHAB246_MIN_ACCEPTANCE_FORM_SCORE &&
    computedScore <= REHAB246_MAX_FORM_SCORE;

  const allPassed =
    params.cycleCompleted &&
    params.targetReached &&
    params.landmarksReliable &&
    formPassed &&
    meetsMinScore;

  if (allPassed) {
    return {
      decision: 'ACCEPTED',
      cycleCompleted: true,
      targetReached: true,
      landmarksReliable: true,
      formPassed: true,
      meetsMinScore: true,
      formScore: computedScore,
      rejectionCode: 'NONE',
      rejectionReasonEn: 'OK',
      rejectionReasonUr: 'درست',
    };
  }

  let rejectionCode = 'LOW_FORM_SCORE';
  let rejectionReasonEn = `Form score ${computedScore}% below ${REHAB246_MIN_ACCEPTANCE_FORM_SCORE}% threshold`;
  let rejectionReasonUr = `فارم اسکور ${computedScore}% ہے جو ${REHAB246_MIN_ACCEPTANCE_FORM_SCORE}% سے کم ہے`;

  if (!params.landmarksReliable) {
    rejectionCode = 'TRACKING_UNRELIABLE';
    rejectionReasonEn = 'Tracking interrupted during repetition';
    rejectionReasonUr = 'حرکت کے دوران ٹریکنگ منقطع ہو گئی';
  } else if (!params.cycleCompleted) {
    rejectionCode = 'INCOMPLETE_CYCLE';
    rejectionReasonEn = 'Return to starting position not completed';
    rejectionReasonUr = 'ابتدائی پوزیشن پر واپسی مکمل نہیں ہوئی';
  } else if (!params.targetReached) {
    rejectionCode = 'TARGET_NOT_REACHED';
    rejectionReasonEn = `Target angle not reached (${Math.round(params.peakAngleDeg)}° / ${Math.round(params.targetAngleDeg)}°)`;
    rejectionReasonUr = `ہدف زاویہ حاصل نہیں ہوا (${Math.round(params.peakAngleDeg)}° / ${Math.round(params.targetAngleDeg)}°)`;
  } else if (!formPassed) {
    const primary = params.violations[0];
    rejectionCode = primary.code;
    rejectionReasonEn = primary.title_en;
    rejectionReasonUr = primary.title_ur;
  }

  const finalRejectedScore =
    !formPassed || !params.targetReached || !params.cycleCompleted || !params.landmarksReliable
      ? Math.min(REHAB246_MIN_ACCEPTANCE_FORM_SCORE - 1, computedScore)
      : computedScore;

  return {
    decision: 'REJECTED',
    cycleCompleted: params.cycleCompleted,
    targetReached: params.targetReached,
    landmarksReliable: params.landmarksReliable,
    formPassed,
    meetsMinScore,
    formScore: finalRejectedScore,
    rejectionCode,
    rejectionReasonEn,
    rejectionReasonUr,
  };
}

export function isRehab246AppExercise(exerciseId: number): boolean {
  return isExerciseSupportedByRehab246Model(exerciseId);
}

/**
 * Worst-case posture & alignment telemetry accumulated across a single active
 * repetition cycle for REHAB24-6 exercises (6, 7, 9).
 */
export interface Rehab246CyclePostureStats {
  maxTrunkLeanDeg: number;
  maxPelvicTiltDeg: number;
  minLiftingKneeDeg: number;
  maxKneeValgusNorm: number;
  maxKneeAsymmetryDeg: number;
  maxKneeOverToeNorm: number;
}

export function createInitialRehab246CyclePostureStats(): Rehab246CyclePostureStats {
  return {
    maxTrunkLeanDeg: 0,
    maxPelvicTiltDeg: 0,
    minLiftingKneeDeg: 180,
    maxKneeValgusNorm: 0,
    maxKneeAsymmetryDeg: 0,
    maxKneeOverToeNorm: 0,
  };
}

export function updateRehab246CyclePostureStats(
  prev: Rehab246CyclePostureStats,
  sample: Partial<Rehab246CyclePostureStats>,
): Rehab246CyclePostureStats {
  return {
    maxTrunkLeanDeg: Math.max(prev.maxTrunkLeanDeg, sample.maxTrunkLeanDeg ?? 0),
    maxPelvicTiltDeg: Math.max(prev.maxPelvicTiltDeg, sample.maxPelvicTiltDeg ?? 0),
    minLiftingKneeDeg: Math.min(
      prev.minLiftingKneeDeg,
      sample.minLiftingKneeDeg ?? 180,
    ),
    maxKneeValgusNorm: Math.max(
      prev.maxKneeValgusNorm,
      sample.maxKneeValgusNorm ?? 0,
    ),
    maxKneeAsymmetryDeg: Math.max(
      prev.maxKneeAsymmetryDeg,
      sample.maxKneeAsymmetryDeg ?? 0,
    ),
    maxKneeOverToeNorm: Math.max(
      prev.maxKneeOverToeNorm,
      sample.maxKneeOverToeNorm ?? 0,
    ),
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Computes sub-threshold posture drift penalty (0..8 pts) when posture approaches
 * error limits without triggering a hard violation. Returns 0 for clean posture.
 */
function computePostureDriftPenalty(
  exerciseId: number,
  stats: Rehab246CyclePostureStats,
): number {
  let penalty = 0;

  if (exerciseId === 6) {
    // Leg Abduction: hard limits are trunk > 24°, pelvis > 18°, knee < 150°
    if (stats.maxTrunkLeanDeg > 18) {
      penalty += Math.min(4, ((stats.maxTrunkLeanDeg - 18) / 6) * 4);
    }
    if (stats.maxPelvicTiltDeg > 13) {
      penalty += Math.min(3, ((stats.maxPelvicTiltDeg - 13) / 5) * 3);
    }
    if (stats.minLiftingKneeDeg < 158) {
      penalty += Math.min(4, ((158 - stats.minLiftingKneeDeg) / 8) * 4);
    }
  } else if (exerciseId === 7) {
    // Squat: hard limits are trunk > 48°, valgus > 0.24, frontal asymmetry > 28°
    if (stats.maxTrunkLeanDeg > 42) {
      penalty += Math.min(4, ((stats.maxTrunkLeanDeg - 42) / 6) * 4);
    }
    if (stats.maxKneeValgusNorm > 0.18) {
      penalty += Math.min(4, ((stats.maxKneeValgusNorm - 0.18) / 0.06) * 4);
    }
    if (stats.maxKneeAsymmetryDeg > 20) {
      penalty += Math.min(3, ((stats.maxKneeAsymmetryDeg - 20) / 8) * 3);
    }
  } else if (exerciseId === 9) {
    // Forward Lunge: hard limits are trunk > 30°, knee-over-toe > 0.55
    if (stats.maxTrunkLeanDeg > 22) {
      penalty += Math.min(4, ((stats.maxTrunkLeanDeg - 22) / 8) * 4);
    }
    if (stats.maxKneeOverToeNorm > 0.45) {
      penalty += Math.min(4, ((stats.maxKneeOverToeNorm - 0.45) / 0.10) * 4);
    }
  }

  return Math.min(8, Math.round(penalty));
}

/**
 * Computes a smooth, real-time biomechanical form score (0-100%) during an active
 * REHAB24-6 repetition (`CONCENTRIC` / `PEAK` / `ECCENTRIC`).
 *
 * Key stability guarantee:
 * - While a patient is moving cleanly toward the target angle with zero form violations,
 *   the live score reflects clean posture (94-100%) and NEVER temporarily flashes
 *   an "incorrect" (< 90%) score mid-repetition only to flip to correct later.
 * - Any live form violation immediately drops the live score below 90%.
 */
export function computeRehab246LiveFormScore(params: {
  exerciseId: number;
  postureStats: Rehab246CyclePostureStats;
  activeViolations: readonly MovementRuleViolation[];
  cycleViolations: readonly MovementRuleViolation[];
  directionReversals: number;
}): number {
  const driftPenalty = computePostureDriftPenalty(
    params.exerciseId,
    params.postureStats,
  );
  const violationCount = Math.max(
    params.activeViolations.length,
    params.cycleViolations.length,
  );
  const violationPenalty = violationCount > 0 ? 22 + (violationCount - 1) * 10 : 0;
  const reversalPenalty =
    params.directionReversals >= 3
      ? 18
      : params.directionReversals > 0
        ? params.directionReversals * 3
        : 0;

  return clamp(
    Math.round(100 - driftPenalty - violationPenalty - reversalPenalty),
    0,
    REHAB246_MAX_FORM_SCORE,
  );
}

/**
 * Computes the final, locked repetition form score (0-100%) for REHAB24-6 exercises
 * upon completion of a movement cycle (NO artificial 90% floor).
 *
 * Scoring breakdown (100 points total):
 * - 60 pts: Therapist target angle / ROM attainment (`60 * min(1, peak / target)`).
 * - 40 pts: Biomechanical posture alignment & smooth control (deducts sub-threshold
 *   drift 0..8 pts, erratic reversals, and hard violations).
 *
 * Acceptance rule:
 * - Clean posture (0 violations, valid peak) + ROM near/at therapist target -> 90-100% (ACCEPTED).
 * - Shallow ROM (< ~83% of target) or any form violation -> < 90% (REJECTED).
 */
export function computeRehab246RepetitionFormScore(params: {
  exerciseId: number;
  peakAngleDeg: number;
  targetAngleDeg: number;
  postureStats: Rehab246CyclePostureStats;
  violations: readonly MovementRuleViolation[];
  validPeakObserved: boolean;
  directionReversals: number;
}): number {
  const safeTarget = Math.max(1, params.targetAngleDeg);
  const romRatio = clamp(params.peakAngleDeg / safeTarget, 0, 1);
  const romPoints = romRatio * 60;

  const driftPenalty = computePostureDriftPenalty(
    params.exerciseId,
    params.postureStats,
  );
  const reversalPenalty =
    params.directionReversals >= 3
      ? 20
      : params.directionReversals > 0
        ? params.directionReversals * 4
        : 0;
  const violationPenalty =
    params.violations.length > 0 ? 25 + (params.violations.length - 1) * 12 : 0;
  const invalidPeakPenalty = params.validPeakObserved ? 0 : 20;

  const postureAndControlPoints = Math.max(
    0,
    40 - driftPenalty - reversalPenalty - violationPenalty - invalidPeakPenalty,
  );

  let score = Math.round(romPoints + postureAndControlPoints);

  // Hard safety invariant: any form violation or missing valid peak can NEVER reach 90%
  if (params.violations.length > 0 || !params.validPeakObserved) {
    score = Math.min(REHAB246_MIN_ACCEPTANCE_FORM_SCORE - 1, score);
  }

  return clamp(score, 0, REHAB246_MAX_FORM_SCORE);
}

/**
 * Strictly enforces the 90-100% acceptance criterion for REHAB24-6 exercises.
 */
export function isRehab246RepetitionAccepted(params: {
  formScore: number;
  violations: readonly MovementRuleViolation[];
  validPeakObserved: boolean;
}): boolean {
  return (
    params.violations.length === 0 &&
    params.validPeakObserved &&
    Number.isFinite(params.formScore) &&
    params.formScore >= REHAB246_MIN_ACCEPTANCE_FORM_SCORE &&
    params.formScore <= REHAB246_MAX_FORM_SCORE
  );
}

/**
 * Synchronized, race-proof state snapshot for REHAB24-6 evaluation stability.
 */
export interface Rehab246StabilitySnapshot {
  generation: number;
  evaluationSeq: number;
  evaluatedRepIndex: number | null;
  isRepResultLocked: boolean;
  source: 'rep_locked' | 'live_preview' | null;
  evaluatedTimestampMs: number | null;
  evaluatedFrameStartMs: number | null;
  evaluatedFrameEndMs: number | null;
  correctnessProbability: number | null;
  correctnessPercent: number | null;
  prediction: 'correct' | 'incorrect' | null;
  lockedFormScore: number | null;
  lastAccepted: boolean | null;
  lastLatencyMs: number | null;
}

export interface Rehab246EvaluationUpdateInput {
  generation: number;
  expectedGeneration: number;
  evaluationSeq: number;
  evaluatedRepIndex: number | null;
  source: 'rep_locked' | 'live_preview';
  evaluatedTimestampMs: number;
  evaluatedFrameStartMs: number | null;
  evaluatedFrameEndMs: number | null;
  correctnessProbability: number;
  correctnessPercent: number;
  prediction: 'correct' | 'incorrect';
  lockedFormScore: number | null;
  lastAccepted: boolean | null;
  lastLatencyMs: number | null;
}

export function createInitialRehab246StabilitySnapshot(
  generation: number = 0,
): Rehab246StabilitySnapshot {
  return {
    generation,
    evaluationSeq: 0,
    evaluatedRepIndex: null,
    isRepResultLocked: false,
    source: null,
    evaluatedTimestampMs: null,
    evaluatedFrameStartMs: null,
    evaluatedFrameEndMs: null,
    correctnessProbability: null,
    correctnessPercent: null,
    prediction: null,
    lockedFormScore: null,
    lastAccepted: null,
    lastLatencyMs: null,
  };
}

/**
 * Atomic, monotonic state transition guard for REHAB24-6 evaluations.
 *
 * Guarantees:
 * 1. Stale generation results (from prior exercise/session) are discarded.
 * 2. Out-of-order / delayed evaluations (older sequence or older timestamp) are discarded.
 * 3. Live/rolling previews can NEVER overwrite an already-locked repetition result.
 * 4. Once a repetition attempt index is evaluated and locked, it can NEVER be
 *    mutated retrospectively; only a strictly newer repetition attempt can advance state.
 */
export function applyRehab246EvaluationUpdate(
  prev: Rehab246StabilitySnapshot,
  incoming: Rehab246EvaluationUpdateInput,
): { applied: boolean; next: Rehab246StabilitySnapshot; rejectReason?: string } {
  if (incoming.generation !== incoming.expectedGeneration) {
    return { applied: false, next: prev, rejectReason: 'STALE_GENERATION' };
  }

  if (incoming.evaluationSeq <= prev.evaluationSeq) {
    return { applied: false, next: prev, rejectReason: 'STALE_SEQUENCE' };
  }

  if (
    prev.evaluatedTimestampMs !== null &&
    incoming.evaluatedTimestampMs < prev.evaluatedTimestampMs
  ) {
    return { applied: false, next: prev, rejectReason: 'STALE_TIMESTAMP' };
  }

  if (prev.isRepResultLocked && incoming.source === 'live_preview') {
    return {
      applied: false,
      next: prev,
      rejectReason: 'LOCKED_REP_IMMUTABLE',
    };
  }

  if (
    prev.isRepResultLocked &&
    incoming.source === 'rep_locked' &&
    prev.evaluatedRepIndex !== null &&
    incoming.evaluatedRepIndex !== null &&
    incoming.evaluatedRepIndex <= prev.evaluatedRepIndex
  ) {
    return {
      applied: false,
      next: prev,
      rejectReason: 'DUPLICATE_OR_OLDER_REP',
    };
  }

  const next: Rehab246StabilitySnapshot = {
    generation: incoming.generation,
    evaluationSeq: incoming.evaluationSeq,
    evaluatedRepIndex: incoming.evaluatedRepIndex,
    isRepResultLocked: incoming.source === 'rep_locked',
    source: incoming.source,
    evaluatedTimestampMs: incoming.evaluatedTimestampMs,
    evaluatedFrameStartMs: incoming.evaluatedFrameStartMs,
    evaluatedFrameEndMs: incoming.evaluatedFrameEndMs,
    correctnessProbability: incoming.correctnessProbability,
    correctnessPercent: incoming.correctnessPercent,
    prediction: incoming.prediction,
    lockedFormScore: incoming.lockedFormScore,
    lastAccepted: incoming.lastAccepted,
    lastLatencyMs: incoming.lastLatencyMs,
  };

  return { applied: true, next };
}

// =============================================================================
// PHYSIOTHERAPIST-DEFINED JOINT ANGLE OVERLAY GEOMETRY (REHAB24-6 EX 6, 7, 9)
// =============================================================================

export interface ScreenPoint2D {
  x: number;
  y: number;
}

export interface Rehab246AngleMarker {
  joint: Joint17Name | 'vertical_ref';
  x: number;
  y: number;
  isVertex: boolean;
}

export interface Rehab246AngleOverlayGeometry {
  exerciseId: 6 | 7 | 9;
  activeSide: 'left' | 'right';
  jointLabelEn: string;
  jointLabelUr: string;
  vertex: ScreenPoint2D;
  rayAEnd: ScreenPoint2D;
  rayBEnd: ScreenPoint2D;
  targetGuideEnd: ScreenPoint2D;
  targetTickPoint: ScreenPoint2D;
  arcPath: string;
  sectorPath: string;
  arcRadius: number;
  markers: Rehab246AngleMarker[];
  currentAngleDeg: number;
  targetAngleDeg: number;
  isTargetReached: boolean;
  progressRatio: number;
  labelPosition: ScreenPoint2D;
  labelText: string;
  statusText: string;
  isReferenceRayDashed: boolean;
}

function hasReliable3DZ(
  a: { z?: number } | undefined,
  b: { z?: number } | undefined,
  c?: { z?: number } | undefined,
): boolean {
  const az = a?.z ?? 0;
  const bz = b?.z ?? 0;
  const cz = c?.z ?? 0;
  if (!Number.isFinite(az) || !Number.isFinite(bz) || !Number.isFinite(cz)) {
    return false;
  }
  return Math.abs(az) > 1e-4 || Math.abs(bz) > 1e-4 || Math.abs(cz) > 1e-4;
}

function angle3PointsDeg(
  a: { x: number; y: number; z?: number },
  b: { x: number; y: number; z?: number },
  c: { x: number; y: number; z?: number },
): number {
  const use3D = hasReliable3DZ(a, b, c);
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v1z = use3D ? (a.z ?? 0) - (b.z ?? 0) : 0;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const v2z = use3D ? (c.z ?? 0) - (b.z ?? 0) : 0;

  const m1 = Math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
  const m2 = Math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z);
  if (m1 < 1e-6 || m2 < 1e-6) {
    return 180;
  }
  const cos = clamp((v1x * v2x + v1y * v2y + v1z * v2z) / (m1 * m2), -1, 1);
  return (Math.acos(cos) * 180) / Math.PI;
}

function legAbductionAngleDegFromLandmarks(
  hip: { x: number; y: number; z?: number },
  ankle: { x: number; y: number; z?: number },
  otherHip?: { x: number; y: number; z?: number } | null,
): number {
  return computeOutwardLegAbductionDeg(hip, ankle, otherHip);
}

/**
 * Builds SVG arc + filled sector paths along the shortest angular sweep between
 * `startAngleRad` and `endAngleRad` centered at `vertex`.
 */
function buildShortestSvgArcPaths(
  vertex: ScreenPoint2D,
  radius: number,
  startAngleRad: number,
  endAngleRad: number,
): {
  arcPath: string;
  sectorPath: string;
  bisectorAngleRad: number;
  signedDeltaRad: number;
} {
  let delta = endAngleRad - startAngleRad;
  while (delta > Math.PI) delta -= 2 * Math.PI;
  while (delta < -Math.PI) delta += 2 * Math.PI;

  const absDelta = Math.abs(delta);
  const clampedDelta =
    absDelta < 0.03 ? (delta >= 0 ? 0.03 : -0.03) : delta;
  const effectiveEnd = startAngleRad + clampedDelta;

  const sx = vertex.x + radius * Math.cos(startAngleRad);
  const sy = vertex.y + radius * Math.sin(startAngleRad);
  const ex = vertex.x + radius * Math.cos(effectiveEnd);
  const ey = vertex.y + radius * Math.sin(effectiveEnd);

  const largeArcFlag = Math.abs(clampedDelta) > Math.PI ? 1 : 0;
  const sweepFlag = clampedDelta >= 0 ? 1 : 0;

  const arcPath = `M ${sx.toFixed(1)} ${sy.toFixed(1)} A ${radius.toFixed(1)} ${radius.toFixed(1)} 0 ${largeArcFlag} ${sweepFlag} ${ex.toFixed(1)} ${ey.toFixed(1)}`;
  const sectorPath = `M ${vertex.x.toFixed(1)} ${vertex.y.toFixed(1)} L ${sx.toFixed(1)} ${sy.toFixed(1)} A ${radius.toFixed(1)} ${radius.toFixed(1)} 0 ${largeArcFlag} ${sweepFlag} ${ex.toFixed(1)} ${ey.toFixed(1)} Z`;
  const bisectorAngleRad = startAngleRad + clampedDelta * 0.5;

  return {
    arcPath,
    sectorPath,
    bisectorAngleRad,
    signedDeltaRad: clampedDelta,
  };
}

/**
 * Computes physiotherapist-defined live joint angle overlay geometry ONLY for the
 * 3 REHAB24-6 exercises (`6` Leg Abduction, `7` Squat, `9` Forward Lunge).
 *
 * - Reads the therapist's exact `targetAngleDeg` (never replaces therapist prescriptions).
 * - Calculates actual joint angle from MediaPipe's live 3D/normalized pose landmarks.
 * - Returns arc path, sector path, connecting ray coordinates, target guide ray,
 *   joint markers, numerical angle readout, and target-reached indicator.
 */
export function computeRehab246AngleOverlayGeometry(params: {
  exerciseId: number;
  frame: NormalizedPoseFrame | null;
  smoothedJoints: Record<Joint17Name, FilteredJointOutput> | null;
  screenPoints: Partial<Record<Joint17Name, ScreenPoint2D>> | null;
  targetAngleDeg: number;
  preferredSide?: 'left' | 'right' | 'bilateral';
  viewportWidth: number;
  viewportHeight: number;
  language?: SupportedLanguage;
}): Rehab246AngleOverlayGeometry | null {
  const {
    exerciseId,
    frame,
    smoothedJoints,
    screenPoints,
    targetAngleDeg,
    preferredSide,
    viewportWidth,
    viewportHeight,
    language = 'en',
  } = params;

  if (exerciseId !== 6 && exerciseId !== 7 && exerciseId !== 9) {
    return null;
  }
  if (!frame || !smoothedJoints || !screenPoints) {
    return null;
  }
  if (!Number.isFinite(targetAngleDeg) || targetAngleDeg <= 0) {
    return null;
  }

  const safeTargetDeg = Math.round(targetAngleDeg);
  const isUr = language === 'ur';

  const getSmoothedLandmark = (name: Joint17Name) => {
    const s = smoothedJoints[name];
    const raw = frame.joints[name];
    if (!s || s.isMissing || !screenPoints[name]) {
      return null;
    }
    return {
      x: s.x,
      y: s.y,
      z: raw?.z ?? 0,
      confidence: s.confidence,
      screen: screenPoints[name]!,
    };
  };

  if (exerciseId === 6) {
    // REHAB24-6 Ex4: Leg Abduction — hip abduction angle from vertical downward reference
    const lHip = getSmoothedLandmark('left_hip');
    const lKnee = getSmoothedLandmark('left_knee');
    const lAnkle = getSmoothedLandmark('left_ankle');
    const rHip = getSmoothedLandmark('right_hip');
    const rKnee = getSmoothedLandmark('right_knee');
    const rAnkle = getSmoothedLandmark('right_ankle');

    const leftReady = Boolean(lHip && lKnee && lAnkle);
    const rightReady = Boolean(rHip && rKnee && rAnkle);
    if (!leftReady && !rightReady) {
      return null;
    }

    const leftDeg =
      lHip && lAnkle ? legAbductionAngleDegFromLandmarks(lHip, lAnkle, rHip) : -1;
    const rightDeg =
      rHip && rAnkle ? legAbductionAngleDegFromLandmarks(rHip, rAnkle, lHip) : -1;

    let activeSide: 'left' | 'right' = 'left';
    // Strictly honor anatomical locked working side when specified ('left' or 'right')
    if (preferredSide === 'left' && leftReady) {
      activeSide = 'left';
    } else if (preferredSide === 'right' && rightReady) {
      activeSide = 'right';
    } else if (!leftReady) {
      activeSide = 'right';
    } else if (!rightReady) {
      activeSide = 'left';
    } else if (rightDeg > leftDeg + 4) {
      activeSide = 'right';
    } else if (leftDeg > rightDeg + 4) {
      activeSide = 'left';
    } else if (preferredSide === 'right') {
      activeSide = 'right';
    }

    const hip = activeSide === 'right' ? rHip! : lHip!;
    const knee = activeSide === 'right' ? rKnee! : lKnee!;
    const ankle = activeSide === 'right' ? rAnkle! : lAnkle!;
    const otherHip = activeSide === 'right' ? lHip : rHip;

    const currentAngleDeg = clamp(
      legAbductionAngleDegFromLandmarks(hip, ankle, otherHip),
      0,
      120,
    );
    const thresholds = getRehab246ExerciseThresholds(6, safeTargetDeg);
    const isTargetReached = currentAngleDeg >= thresholds.targetAchievementDeg;
    const progressRatio = clamp(currentAngleDeg / safeTargetDeg, 0, 1);

    const vertex = hip.screen;
    const legPixelLen = Math.max(
      48,
      Math.hypot(ankle.screen.x - vertex.x, ankle.screen.y - vertex.y),
    );
    const refRayLen = Math.min(legPixelLen, Math.max(64, viewportHeight * 0.24));
    // Vertical downward 0° reference ray (screen +Y is downward)
    const rayAEnd: ScreenPoint2D = {
      x: vertex.x,
      y: Math.min(viewportHeight - 24, vertex.y + refRayLen),
    };
    const rayBEnd = ankle.screen;

    // Determine outward horizontal abduction sign on screen (+1 right, -1 left)
    let outwardSign = 1;
    if (Math.abs(ankle.screen.x - vertex.x) > 8) {
      outwardSign = ankle.screen.x >= vertex.x ? 1 : -1;
    } else if (otherHip) {
      outwardSign = vertex.x >= otherHip.screen.x ? 1 : -1;
    } else {
      outwardSign = activeSide === 'left' ? 1 : -1;
    }

    const vertAngleRad = Math.PI / 2; // straight down (+Y)
    const legAngleRad = Math.atan2(
      rayBEnd.y - vertex.y,
      rayBEnd.x - vertex.x,
    );
    const targetRad = (safeTargetDeg * Math.PI) / 180;
    const targetAngleScreenRad = vertAngleRad - outwardSign * targetRad;

    const guideLen = Math.min(legPixelLen * 0.92, Math.max(68, viewportHeight * 0.22));
    const targetGuideEnd: ScreenPoint2D = {
      x: vertex.x + guideLen * Math.cos(targetAngleScreenRad),
      y: vertex.y + guideLen * Math.sin(targetAngleScreenRad),
    };

    const arcRadius = clamp(legPixelLen * 0.34, 30, 56);
    const { arcPath, sectorPath, bisectorAngleRad } = buildShortestSvgArcPaths(
      vertex,
      arcRadius,
      vertAngleRad,
      legAngleRad,
    );
    const targetTickPoint: ScreenPoint2D = {
      x: vertex.x + arcRadius * Math.cos(targetAngleScreenRad),
      y: vertex.y + arcRadius * Math.sin(targetAngleScreenRad),
    };

    const labelDist = arcRadius + 42;
    const rawLabelX =
      vertex.x +
      Math.cos(currentAngleDeg >= 8 ? bisectorAngleRad : targetAngleScreenRad) *
        labelDist;
    const rawLabelY =
      vertex.y +
      Math.sin(currentAngleDeg >= 8 ? bisectorAngleRad : targetAngleScreenRad) *
        labelDist;

    const labelPosition: ScreenPoint2D = {
      x: clamp(rawLabelX, 68, Math.max(68, viewportWidth - 68)),
      y: clamp(rawLabelY, 90, Math.max(90, viewportHeight - 130)),
    };

    return {
      exerciseId: 6,
      activeSide,
      jointLabelEn: 'Hip Abduction',
      jointLabelUr: 'ٹانگ کا زاویہ',
      vertex,
      rayAEnd,
      rayBEnd,
      targetGuideEnd,
      targetTickPoint,
      arcPath,
      sectorPath,
      arcRadius,
      markers: [
        { joint: `${activeSide}_hip`, x: vertex.x, y: vertex.y, isVertex: true },
        { joint: `${activeSide}_knee`, x: knee.screen.x, y: knee.screen.y, isVertex: false },
        { joint: `${activeSide}_ankle`, x: rayBEnd.x, y: rayBEnd.y, isVertex: false },
      ],
      currentAngleDeg,
      targetAngleDeg: safeTargetDeg,
      isTargetReached,
      progressRatio,
      labelPosition,
      labelText: isTargetReached
        ? `${currentAngleDeg}° / ${safeTargetDeg}° ✓`
        : `${currentAngleDeg}° / ${safeTargetDeg}°`,
      statusText: isTargetReached
        ? isUr
          ? 'ہدف مکمل ✓'
          : 'Target Reached ✓'
        : isUr
          ? `ہدف ${safeTargetDeg}°`
          : `Target ${safeTargetDeg}°`,
      isReferenceRayDashed: true,
    };
  }

  // REHAB24-6 Ex6 (Squat #7) & Ex5 (Forward Lunge #9):
  // Knee flexion excursion angle (0° straight -> targetAngleDeg° flexed) at knee vertex
  const lHip = getSmoothedLandmark('left_hip');
  const lKnee = getSmoothedLandmark('left_knee');
  const lAnkle = getSmoothedLandmark('left_ankle');
  const rHip = getSmoothedLandmark('right_hip');
  const rKnee = getSmoothedLandmark('right_knee');
  const rAnkle = getSmoothedLandmark('right_ankle');

  const leftReady = Boolean(lHip && lKnee && lAnkle);
  const rightReady = Boolean(rHip && rKnee && rAnkle);
  if (!leftReady && !rightReady) {
    return null;
  }

  const leftKneeInteriorDeg =
    lHip && lKnee && lAnkle ? angle3PointsDeg(lHip, lKnee, lAnkle) : 180;
  const rightKneeInteriorDeg =
    rHip && rKnee && rAnkle ? angle3PointsDeg(rHip, rKnee, rAnkle) : 180;

  let activeSide: 'left' | 'right' = 'left';
  if (exerciseId === 9) {
    // Forward Lunge: strictly lock onto preferredSide when prescribed so the overlay
    // NEVER switches to the opposite leg mid-repetition if a landmark briefly drops out.
    if (preferredSide === 'left') {
      if (!leftReady) {
        return null;
      }
      activeSide = 'left';
    } else if (preferredSide === 'right') {
      if (!rightReady) {
        return null;
      }
      activeSide = 'right';
    } else if (!leftReady) {
      activeSide = 'right';
    } else if (!rightReady) {
      activeSide = 'left';
    } else {
      activeSide = rightKneeInteriorDeg < leftKneeInteriorDeg - 4 ? 'right' : 'left';
    }
  } else if (!leftReady) {
    activeSide = 'right';
  } else if (!rightReady) {
    activeSide = 'left';
  } else {
    // Squat (bilateral): anchor arc on the side with higher average joint confidence
    const leftConf =
      ((lHip?.confidence ?? 0) + (lKnee?.confidence ?? 0) + (lAnkle?.confidence ?? 0)) /
      3;
    const rightConf =
      ((rHip?.confidence ?? 0) + (rKnee?.confidence ?? 0) + (rAnkle?.confidence ?? 0)) /
      3;
    activeSide = rightConf > leftConf + 0.05 ? 'right' : 'left';
  }

  const hip = activeSide === 'right' ? rHip! : lHip!;
  const knee = activeSide === 'right' ? rKnee! : lKnee!;
  const ankle = activeSide === 'right' ? rAnkle! : lAnkle!;

  // For Squat (#7), match bilateral analyzer when both knees are visible; for Lunge (#9), use front knee
  const currentAngleDeg =
    exerciseId === 7 && leftReady && rightReady
      ? Math.round(
          Math.max(0, 180 - (leftKneeInteriorDeg + rightKneeInteriorDeg) / 2),
        )
      : Math.round(
          Math.max(
            0,
            180 - (activeSide === 'right' ? rightKneeInteriorDeg : leftKneeInteriorDeg),
          ),
        );

  const isTargetReached = currentAngleDeg >= safeTargetDeg;
  const progressRatio = clamp(currentAngleDeg / safeTargetDeg, 0, 1);

  const vertex = knee.screen;
  const rayAEnd = hip.screen;
  const rayBEnd = ankle.screen;

  const thighLen = Math.hypot(rayAEnd.x - vertex.x, rayAEnd.y - vertex.y);
  const shinLen = Math.hypot(rayBEnd.x - vertex.x, rayBEnd.y - vertex.y);
  const minSegLen = Math.max(36, Math.min(thighLen, shinLen));
  const arcRadius = clamp(minSegLen * 0.36, 26, 50);

  const thighAngleRad = Math.atan2(rayAEnd.y - vertex.y, rayAEnd.x - vertex.x);
  const shinAngleRad = Math.atan2(rayBEnd.y - vertex.y, rayBEnd.x - vertex.x);

  const { arcPath, sectorPath, bisectorAngleRad, signedDeltaRad } =
    buildShortestSvgArcPaths(vertex, arcRadius, thighAngleRad, shinAngleRad);

  // Target guide ray from knee indicating the therapist-prescribed interior knee bend (180 - targetAngleDeg)
  const targetInteriorRad = ((180 - clamp(safeTargetDeg, 15, 165)) * Math.PI) / 180;
  const bendSign = signedDeltaRad >= 0 ? -1 : 1;
  const targetThighAngleRad = shinAngleRad + bendSign * targetInteriorRad;
  const guideLen = Math.min(thighLen, Math.max(56, minSegLen * 0.85));
  const targetGuideEnd: ScreenPoint2D = {
    x: vertex.x + guideLen * Math.cos(targetThighAngleRad),
    y: vertex.y + guideLen * Math.sin(targetThighAngleRad),
  };
  const targetTickPoint: ScreenPoint2D = {
    x: vertex.x + arcRadius * Math.cos(targetThighAngleRad),
    y: vertex.y + arcRadius * Math.sin(targetThighAngleRad),
  };

  // Position label cleanly beside the knee vertex along the bisector
  const labelDist = arcRadius + 46;
  const labelPosition: ScreenPoint2D = {
    x: clamp(
      vertex.x + Math.cos(bisectorAngleRad) * labelDist,
      68,
      Math.max(68, viewportWidth - 68),
    ),
    y: clamp(
      vertex.y + Math.sin(bisectorAngleRad) * labelDist,
      90,
      Math.max(90, viewportHeight - 130),
    ),
  };

  return {
    exerciseId: exerciseId === 7 ? 7 : 9,
    activeSide,
    jointLabelEn: exerciseId === 7 ? 'Knee Flexion' : 'Front Knee',
    jointLabelUr: exerciseId === 7 ? 'گھٹنے کا زاویہ' : 'سامنے گھٹنا',
    vertex,
    rayAEnd,
    rayBEnd,
    targetGuideEnd,
    targetTickPoint,
    arcPath,
    sectorPath,
    arcRadius,
    markers: [
      { joint: `${activeSide}_hip`, x: rayAEnd.x, y: rayAEnd.y, isVertex: false },
      { joint: `${activeSide}_knee`, x: vertex.x, y: vertex.y, isVertex: true },
      { joint: `${activeSide}_ankle`, x: rayBEnd.x, y: rayBEnd.y, isVertex: false },
    ],
    currentAngleDeg,
    targetAngleDeg: safeTargetDeg,
    isTargetReached,
    progressRatio,
    labelPosition,
    labelText: isTargetReached
      ? `${currentAngleDeg}° / ${safeTargetDeg}° ✓`
      : `${currentAngleDeg}° / ${safeTargetDeg}°`,
    statusText: isTargetReached
      ? isUr
        ? 'ہدف مکمل ✓'
        : 'Target Reached ✓'
      : isUr
        ? `ہدف ${safeTargetDeg}°`
        : `Target ${safeTargetDeg}°`,
    isReferenceRayDashed: false,
  };
}
