import {
  CaptureQualityStatus,
  ExerciseDefinition,
  Joint17Name,
  MovementPhase,
  MovementRuleViolation,
  NormalizedPoseFrame,
} from '../../types';
import {
  calculateJointAngleDeg,
  calculateTrunkLeanDeg,
} from '../../utils/geometry';
import {
  forwardLungeProtocol,
  hipFlexionProtocol,
  legAbductionProtocol,
  lumbarFlexionProtocol,
  shoulderCircumductionProtocol,
  shoulderExternalRotationProtocol,
  squatProtocol,
} from '../../data/exerciseProtocols';
import { analyzeForwardLungeFrame } from '../exerciseAnalysis/forwardLungeAnalyzer';
import { analyzeHipFlexionFrame } from '../exerciseAnalysis/hipFlexionAnalyzer';
import {
  analyzeLegAbductionFrame,
  computeLegThighAbductionDeg,
  computeLegVerticalElevationDeg,
} from '../exerciseAnalysis/legAbductionAnalyzer';
import { analyzeLumbarFlexionFrame } from '../exerciseAnalysis/lumbarFlexionAnalyzer';
import { analyzeShoulderCircumductionFrame } from '../exerciseAnalysis/shoulderCircumductionAnalyzer';
import { analyzeShoulderExternalRotationFrame } from '../exerciseAnalysis/shoulderExternalRotationAnalyzer';
import { analyzeSquatFrame } from '../exerciseAnalysis/squatAnalyzer';
import { evaluateShoulderAbductionFrame } from './shoulderAbductionEvaluator';
import {
  CircumductionCycleTracker,
  createInitialCircumductionTracker,
  createInitialCyclicRepTracker,
  CyclicRepTracker,
  evaluateShoulderCircumductionStep,
  ExerciseFrameValidation,
  validateHipFlexionMovement,
  validateLumbarFlexionMovement,
  validateShoulderAbductionMovement,
  validateShoulderExternalRotationMovement,
} from './exerciseRepValidator';
import {
  computeRehab246LiveFormScore,
  createInitialRehab246CyclePostureStats,
  createInitialRehab246RepTracker,
  evaluateRehab246AttemptDecision,
  getRehab246ExerciseThresholds,
  isRehab246AppExercise,
  Rehab246AttemptDecision,
  Rehab246CyclePostureStats,
  Rehab246RepPhase,
  Rehab246RepTracker,
  updateRehab246CyclePostureStats,
} from '../ai/rehab246Evaluation';
import {
  getExerciseLateralityPolicy,
  normalizeLateralitySelection,
} from './laterality';

export type ForwardLungeCyclePhase =
  | 'UNINITIALIZED'
  | 'STANDING'
  | 'LOWERING'
  | 'BOTTOM'
  | 'RISING';

export interface ForwardLungeCycleTracker {
  phase: ForwardLungeCyclePhase;
  lockedSide: 'left' | 'right' | null;
  startKneeAngleDeg: number;
  currentKneeAngleDeg: number;
  minKneeAngleDeg: number;
  maxRiseKneeAngleDeg: number;
  lastCompletedMinKneeAngleDeg: number | null;
  loweringObserved: boolean;
  bottomReached: boolean;
  risingObserved: boolean;
  loweringFrames: number;
  bottomFrames: number;
  risingFrames: number;
  recentRawKneeAngles: number[];
}

export function createInitialForwardLungeTracker(): ForwardLungeCycleTracker {
  return {
    phase: 'UNINITIALIZED',
    lockedSide: null,
    startKneeAngleDeg: 180,
    currentKneeAngleDeg: 180,
    minKneeAngleDeg: 180,
    maxRiseKneeAngleDeg: 180,
    lastCompletedMinKneeAngleDeg: null,
    loweringObserved: false,
    bottomReached: false,
    risingObserved: false,
    loweringFrames: 0,
    bottomFrames: 0,
    risingFrames: 0,
    recentRawKneeAngles: [],
  };
}

function medianOfRecentAngles(values: readonly number[]): number {
  if (values.length === 0) {
    return 180;
  }
  if (values.length < 3) {
    return values[values.length - 1];
  }
  const sorted = [...values.slice(-3)].sort((a, b) => a - b);
  return sorted[1];
}

export interface ExerciseRepetitionCounters {
  repCount: number;
  rejectedCount: number;
}

export interface RuleDebugTelemetry {
  exerciseId: number;
  poseAvgConfidence: number;
  frameReliable: boolean;
  qualityGateReady: boolean;
  qualityGateReason: string;
  startPositionValid: boolean;
  phase: MovementPhase;
  measuredAngleDeg: number;
  peakAngleDeg: number;
  targetAngleDeg: number;
  startThresholdDeg: number;
  peakThresholdDeg: number;
  restThresholdDeg: number;
  trunkInclinationDeg: number | null;
  elbowAngleDeg: number | null;
  movementDirection: 'increasing' | 'decreasing' | 'steady' | 'CW' | 'CCW' | 'none';
  activeSide: string;
  accumulatedSweepDeg: number;
  elbowSweepDeg: number;
  quadrantsVisited: number;
  circularityRatio: number;
  validatorRejectionReason: string;
  attemptState: RuleEngineState['attemptState'];
  validPeakObserved: boolean;
  directionReversals: number;
  transientPauseFrames: number;
  completedRepCount: number;
  rejectedCount: number;
  jointCoords: string;
  /** Authoritative REHAB24-6 state machine debug fields (Ex 6, 7, 9). */
  rehab246?: {
    exerciseName: string;
    attemptId: number | null;
    phase: Rehab246RepPhase;
    startAngleDeg: number;
    peakAngleDeg: number;
    currentAngleDeg: number;
    targetAngleDeg: number;
    targetReached: boolean;
    returnDetected: boolean;
    cycleCompleted: boolean;
    trackingQuality: string;
    formScore: number | null;
    decision: Rehab246AttemptDecision;
    rejectionCode: string;
    rejectionReason: string;
    acceptedReps: number;
    rejectedAttempts: number;
    targetReps: number;
  };
}

export interface RuleEngineState {
  exerciseId: number | null;
  exerciseCountsById: Record<number, ExerciseRepetitionCounters>;
  phase: MovementPhase;
  repCount: number; // Accepted repetitions only for active exercise
  rejectedCount: number; // Rejected / incorrect repetition attempts for active exercise
  attemptState: 'IDLE' | 'IN_PROGRESS' | 'COMPLETED_ACCEPTED' | 'COMPLETED_REJECTED';
  currentSet: number;
  currentRepPeakAngleDeg: number;
  currentRepViolations: MovementRuleViolation[];
  allViolations: MovementRuleViolation[];
  lastMeasuredAngleDeg: number;
  activeCueEn: string;
  activeCueUr: string;
  isPausedByQualityGate: boolean;
  transientPauseFrames: number;
  activeViolations: MovementRuleViolation[];
  activeSide?: 'left' | 'right' | 'bilateral';
  lastCompletedRepTimestampMs?: number;
  circumductionLastBearingDeg?: number | null;
  circumductionAccumulatedDeg?: number;
  circumductionTracker: CircumductionCycleTracker;
  cycleTracker: CyclicRepTracker;
  /** REHAB24-6 (Ex 6, 7, 9) worst-case posture stats accumulated during active cycle. */
  rehab246PostureStats?: Rehab246CyclePostureStats;
  /** REHAB24-6 (Ex 6, 7, 9) live real-time form score during active cycle (null at REST). */
  rehab246LiveFormScore?: number | null;
  /** REHAB24-6 (Ex 6, 7, 9) authoritative exercise-specific repetition state machine tracker. */
  rehab246Tracker?: Rehab246RepTracker;
  /** Forward Lunge (#9) dedicated lowering-and-rising interior bent-knee cycle tracker. */
  forwardLungeTracker?: ForwardLungeCycleTracker;
  debugTelemetry?: RuleDebugTelemetry;
}

export interface CompletedRepetitionData {
  repNo: number;
  setNo: number;
  /** Unique monotonic attempt identifier (populated for REHAB24-6 exercises). */
  attemptId?: number;
  peakAngleDeg: number;
  /** Minimum interior bent-knee angle (hip–knee–ankle, degrees) reached during Forward Lunge (~85°–95°). */
  minKneeAngleDeg?: number;
  /** Selected leg's interior knee angle (degrees) at completion. */
  selectedKneeAngleDeg?: number;
  /** Locked anatomical side used for this repetition. */
  workingSide?: 'left' | 'right' | 'bilateral';
  targetAngleDeg: number;
  ruleFormScore: number;
  isAccepted: boolean;
  rejectionCode?: string;
  rejectionReasonEn?: string;
  rejectionReasonUr?: string;
  violations: MovementRuleViolation[];
}

export interface RuleStepOutput {
  state: RuleEngineState;
  completedRepetition: CompletedRepetitionData | null;
}

export function createInitialRuleEngineState(
  initialSet: number = 1,
  exerciseId: number | null = null,
): RuleEngineState {
  return {
    exerciseId,
    exerciseCountsById: {},
    phase: 'REST',
    repCount: 0,
    rejectedCount: 0,
    attemptState: 'IDLE',
    currentSet: initialSet,
    currentRepPeakAngleDeg: 0,
    currentRepViolations: [],
    allViolations: [],
    lastMeasuredAngleDeg: 0,
    activeCueEn: 'Ready to begin — get into the starting position.',
    activeCueUr: 'تیار ہو جائیں — ابتدائی پوزیشن میں آئیں۔',
    isPausedByQualityGate: false,
    transientPauseFrames: 0,
    activeViolations: [],
    activeSide: 'left',
    lastCompletedRepTimestampMs: undefined,
    circumductionLastBearingDeg: null,
    circumductionAccumulatedDeg: 0,
    circumductionTracker: createInitialCircumductionTracker(),
    cycleTracker: createInitialCyclicRepTracker(),
    rehab246PostureStats: createInitialRehab246CyclePostureStats(),
    rehab246LiveFormScore: null,
    rehab246Tracker: createInitialRehab246RepTracker(),
    forwardLungeTracker: createInitialForwardLungeTracker(),
  };
}

/**
 * Resets any in-progress (pending) repetition cycle while strictly preserving
 * already completed valid repetitions and historical counters.
 * Used on tracking loss, quality-gate pause, or exercise switching.
 */
export function resetPendingRepetitionCycle(
  prevState: RuleEngineState,
  overrides?: {
    isPausedByQualityGate?: boolean;
    activeCueEn?: string;
    activeCueUr?: string;
  },
): RuleEngineState {
  const prevR246 = prevState.rehab246Tracker ?? createInitialRehab246RepTracker();
  return {
    ...prevState,
    phase: 'REST',
    attemptState: 'IDLE',
    currentRepPeakAngleDeg: 0,
    currentRepViolations: [],
    activeViolations: [],
    isPausedByQualityGate:
      overrides?.isPausedByQualityGate ?? prevState.isPausedByQualityGate,
    transientPauseFrames: 0,
    activeCueEn: overrides?.activeCueEn ?? prevState.activeCueEn,
    activeCueUr: overrides?.activeCueUr ?? prevState.activeCueUr,
    circumductionLastBearingDeg: null,
    circumductionAccumulatedDeg: 0,
    circumductionTracker: createInitialCircumductionTracker(),
    cycleTracker: createInitialCyclicRepTracker(),
    rehab246PostureStats: createInitialRehab246CyclePostureStats(),
    rehab246LiveFormScore: null,
    rehab246Tracker: {
      ...prevR246,
      activeAttemptId: null,
      phase: 'IDLE',
      peakAngleDeg: 0,
      minKneeAngleDeg: 180,
      targetReached: false,
      returnDetected: false,
      cycleCompleted: false,
      trackingGraceCount: 0,
      trackingQuality: overrides?.isPausedByQualityGate ? 'TRACKING_LOST' : 'IDLE',
      activeLockedSide: null,
      violationStreakByCode: {},
    },
    forwardLungeTracker: {
      ...createInitialForwardLungeTracker(),
      lastCompletedMinKneeAngleDeg:
        prevState.forwardLungeTracker?.lastCompletedMinKneeAngleDeg ?? null,
    },
  };
}

/**
 * Isolates repetition state per exercise ID so switching exercises can never
 * reuse movement phases, pending peaks, or sweep angles from a prior exercise,
 * while preserving each exercise's already completed valid repetition count.
 */
function ensureExerciseScopedState(
  prevState: RuleEngineState,
  targetExerciseId: number,
): RuleEngineState {
  const existingMap: Record<number, ExerciseRepetitionCounters> = {
    ...(prevState.exerciseCountsById || {}),
  };

  if (prevState.exerciseId === null || prevState.exerciseId === undefined) {
    existingMap[targetExerciseId] = {
      repCount: prevState.repCount,
      rejectedCount: prevState.rejectedCount,
    };
    return {
      ...prevState,
      exerciseId: targetExerciseId,
      exerciseCountsById: existingMap,
      circumductionTracker:
        prevState.circumductionTracker ?? createInitialCircumductionTracker(),
      cycleTracker: prevState.cycleTracker ?? createInitialCyclicRepTracker(),
    };
  }

  if (prevState.exerciseId === targetExerciseId) {
    return {
      ...prevState,
      exerciseCountsById: existingMap,
      circumductionTracker:
        prevState.circumductionTracker ?? createInitialCircumductionTracker(),
      cycleTracker: prevState.cycleTracker ?? createInitialCyclicRepTracker(),
    };
  }

  // Save prior exercise counters before switching
  existingMap[prevState.exerciseId] = {
    repCount: prevState.repCount,
    rejectedCount: prevState.rejectedCount,
  };

  const restored = existingMap[targetExerciseId] ?? {
    repCount: 0,
    rejectedCount: 0,
  };

  return {
    ...resetPendingRepetitionCycle(prevState, {
      isPausedByQualityGate: false,
      activeCueEn: 'Switched exercise — get into the starting position.',
      activeCueUr: 'ورزش تبدیل ہو گئی — ابتدائی پوزیشن میں آئیں۔',
    }),
    exerciseId: targetExerciseId,
    exerciseCountsById: existingMap,
    repCount: restored.repCount,
    rejectedCount: restored.rejectedCount,
    lastCompletedRepTimestampMs: undefined,
    rehab246Tracker: createInitialRehab246RepTracker(),
  };
}

function withSyncedExerciseCounts(state: RuleEngineState): RuleEngineState {
  if (state.exerciseId === null) {
    return state;
  }
  return {
    ...state,
    exerciseCountsById: {
      ...(state.exerciseCountsById || {}),
      [state.exerciseId]: {
        repCount: state.repCount,
        rejectedCount: state.rejectedCount,
      },
    },
  };
}

const MIN_REP_COOLDOWN_MS = 400;
const MIN_CYCLE_DURATION_MS = 250;
const MAX_TRANSIENT_PAUSE_FRAMES = 6;

function computeFrameAvgConfidence(frame: NormalizedPoseFrame): number {
  const vals = Object.values(frame.joints);
  if (vals.length === 0) return 0;
  const sum = vals.reduce((acc, j) => acc + (j.isMissing ? 0 : j.confidence), 0);
  return Number((sum / vals.length).toFixed(2));
}

function summarizeJointCoords(
  frame: NormalizedPoseFrame,
  side: 'left' | 'right' | 'bilateral',
): string {
  const s = side === 'right' ? 'right' : 'left';
  const fmt = (name: keyof NormalizedPoseFrame['joints']) => {
    const p = frame.joints[name];
    return !p || p.isMissing ? '--' : `(${p.x.toFixed(2)},${p.y.toFixed(2)},${p.confidence.toFixed(1)})`;
  };
  return `${s[0].toUpperCase()} sh=${fmt(`${s}_shoulder`)} el=${fmt(`${s}_elbow`)} wr=${fmt(`${s}_wrist`)} hip=${fmt(`${s}_hip`)}`;
}

function buildPausedOrResetState(params: {
  prevState: RuleEngineState;
  frame: NormalizedPoseFrame;
  exercise: ExerciseDefinition;
  qualityStatus: CaptureQualityStatus;
  reason: string;
  cueEn: string;
  cueUr: string;
  forceReset: boolean;
}): RuleEngineState {
  const { prevState, frame, exercise, qualityStatus, reason, cueEn, cueUr, forceReset } = params;
  const nextTransient = (prevState.transientPauseFrames || 0) + 1;
  const shouldReset = forceReset || nextTransient > MAX_TRANSIENT_PAUSE_FRAMES;

  const baseState = shouldReset
    ? resetPendingRepetitionCycle(prevState, {
        isPausedByQualityGate: true,
        activeCueEn: cueEn,
        activeCueUr: cueUr,
      })
    : {
        ...prevState,
        isPausedByQualityGate: true,
        transientPauseFrames: nextTransient,
        activeViolations: [],
        activeCueEn: cueEn,
        activeCueUr: cueUr,
      };

  const telemetry: RuleDebugTelemetry = {
    exerciseId: exercise.exercise_id,
    poseAvgConfidence: computeFrameAvgConfidence(frame),
    frameReliable: false,
    qualityGateReady: qualityStatus.isReady,
    qualityGateReason: qualityStatus.isReady ? 'OK' : qualityStatus.guidanceMessageEn,
    startPositionValid: baseState.cycleTracker.hasValidatedStartPosition,
    phase: baseState.phase,
    measuredAngleDeg: baseState.lastMeasuredAngleDeg,
    peakAngleDeg: baseState.currentRepPeakAngleDeg,
    targetAngleDeg: exercise.default_target_range,
    startThresholdDeg: 0,
    peakThresholdDeg: 0,
    restThresholdDeg: 0,
    trunkInclinationDeg: null,
    elbowAngleDeg: null,
    movementDirection: 'none',
    activeSide: baseState.activeSide ?? 'left',
    accumulatedSweepDeg: Math.round(baseState.circumductionTracker.signedWristSweepDeg),
    elbowSweepDeg: Math.round(baseState.circumductionTracker.signedElbowSweepDeg),
    quadrantsVisited: 0,
    circularityRatio: 0,
    validatorRejectionReason: shouldReset ? `RESET:${reason}` : `PAUSE(${nextTransient}/${MAX_TRANSIENT_PAUSE_FRAMES}):${reason}`,
    attemptState: baseState.attemptState,
    validPeakObserved: baseState.cycleTracker.validPeakObserved,
    directionReversals: baseState.cycleTracker.directionReversals,
    transientPauseFrames: baseState.transientPauseFrames,
    completedRepCount: baseState.repCount,
    rejectedCount: baseState.rejectedCount,
    jointCoords: summarizeJointCoords(frame, baseState.activeSide ?? 'left'),
  };

  return withSyncedExerciseCounts({
    ...baseState,
    debugTelemetry: telemetry,
  });
}

function mapRehab246PhaseToLegacyPhase(phase: Rehab246RepPhase): MovementPhase {
  switch (phase) {
    case 'MOVEMENT_STARTED':
      return 'CONCENTRIC';
    case 'TARGET_REACHED':
      return 'PEAK';
    case 'RETURNING':
      return 'ECCENTRIC';
    case 'IDLE':
    case 'READY':
    case 'COMPLETED':
    default:
      return 'REST';
  }
}

/**
 * Authoritative exercise-specific repetition state machine for the three REHAB24-6
 * exercises (Ex4 Standing Hip Abduction #6, Ex6 Squat #7, Ex5 Forward Lunge #9).
 *
 * Lifecycle:
 *   IDLE -> READY -> MOVEMENT_STARTED -> TARGET_REACHED -> RETURNING -> COMPLETED -> ACCEPTED / REJECTED
 *
 * Key guarantees:
 * - Strictly separates movement completion from form scoring via explicit 5-stage decision pipeline.
 * - Uses hysteresis between rest and start thresholds to prevent standing jitter retries.
 * - Uses a configurable tracking-interruption grace period (default 18 frames / ~600ms) so brief
 *   edge/occlusion glitches pause safely without wiping a valid in-progress movement cycle.
 * - Requires sustained posture violations (>= 4 frames at 30fps, or >= 1 frame at sparse >=140ms intervals)
 *   to prevent single-frame landmark glitches from rejecting clean repetitions.
 * - Guarantees each unique attemptId receives at most one terminal decision (never double-counted).
 */
function processRehab246ExerciseFrame(
  prevState: RuleEngineState,
  frame: NormalizedPoseFrame,
  exercise: ExerciseDefinition,
  therapistTargetRangeDeg: number,
  qualityStatus: CaptureQualityStatus,
  targetReps: number,
  rehab246GraceFrames?: number,
  workingSide?: 'left' | 'right',
): RuleStepOutput {
  const targetDeg =
    therapistTargetRangeDeg > 0
      ? therapistTargetRangeDeg
      : exercise.default_target_range;
  const thresholds = getRehab246ExerciseThresholds(
    exercise.exercise_id,
    targetDeg,
    rehab246GraceFrames,
  );
  const prevTracker: Rehab246RepTracker =
    prevState.rehab246Tracker ??
    createInitialRehab246RepTracker(targetDeg, thresholds.trackingGraceFrames);

  // Ignore duplicate or out-of-order timestamps to prevent double counting on repeated frames
  if (
    prevState.cycleTracker.lastFrameTimestampMs !== null &&
    frame.timestampMs <= prevState.cycleTracker.lastFrameTimestampMs
  ) {
    return {
      state: withSyncedExerciseCounts(prevState),
      completedRepetition: null,
    };
  }

  const frameDeltaMs =
    prevState.cycleTracker.lastFrameTimestampMs !== null
      ? Math.max(1, frame.timestampMs - prevState.cycleTracker.lastFrameTimestampMs)
      : 200;

  const buildRehab246Debug = (params: {
    tracker: Rehab246RepTracker;
    frameReliable: boolean;
    qualityGateReady: boolean;
    qualityGateReason: string;
    trunkInclinationDeg: number | null;
    movementDirection: RuleDebugTelemetry['movementDirection'];
    activeSide: 'left' | 'right' | 'bilateral';
    repCount: number;
    rejectedCount: number;
    attemptState: RuleEngineState['attemptState'];
    liveFormScore: number | null;
    directionReversals: number;
  }): RuleDebugTelemetry => {
    const t = params.tracker;
    const isCompletedOrRest =
      t.phase === 'IDLE' || t.phase === 'READY' || t.phase === 'COMPLETED';
    const showingLastDecision =
      isCompletedOrRest && t.lastDecisionAttemptId !== null;

    const sideForElbow = params.activeSide === 'right' ? 'right' : 'left';
    const elbowAngleDeg =
      !frame.joints[`${sideForElbow}_shoulder`]?.isMissing &&
      !frame.joints[`${sideForElbow}_elbow`]?.isMissing &&
      !frame.joints[`${sideForElbow}_wrist`]?.isMissing
        ? Math.round(
            calculateJointAngleDeg(
              frame.joints[`${sideForElbow}_shoulder`],
              frame.joints[`${sideForElbow}_elbow`],
              frame.joints[`${sideForElbow}_wrist`],
            ),
          )
        : null;

    const shownDecision: Rehab246AttemptDecision = showingLastDecision
      ? t.lastDecision
      : t.activeAttemptId !== null
        ? 'PENDING'
        : t.lastDecision;
    const shownPeak = showingLastDecision
      ? Math.round(t.lastPeakAngleDeg)
      : Math.round(t.peakAngleDeg);
    const shownTargetReached = showingLastDecision
      ? t.lastTargetReached
      : t.targetReached;
    const shownReturnDetected = showingLastDecision
      ? t.lastReturnDetected
      : t.returnDetected;
    const shownCycleCompleted = showingLastDecision
      ? t.lastCycleCompleted
      : t.cycleCompleted;
    const shownFormScore =
      params.liveFormScore !== null
        ? params.liveFormScore
        : t.lastDecisionFormScore;
    const shownRejectionCode =
      t.trackingGraceCount > 0
        ? `GRACE(${t.trackingGraceCount}/${thresholds.trackingGraceFrames})`
        : t.lastRejectionCode;
    const shownRejectionReason =
      t.trackingGraceCount > 0
        ? params.qualityGateReason
        : t.lastRejectionReason;

    return {
      exerciseId: exercise.exercise_id,
      poseAvgConfidence: computeFrameAvgConfidence(frame),
      frameReliable: params.frameReliable,
      qualityGateReady: params.qualityGateReady,
      qualityGateReason: params.qualityGateReason,
      startPositionValid: t.phase !== 'IDLE',
      phase: mapRehab246PhaseToLegacyPhase(t.phase),
      measuredAngleDeg: Math.round(t.currentAngleDeg),
      peakAngleDeg: shownPeak,
      targetAngleDeg: thresholds.targetAngleDeg,
      startThresholdDeg: thresholds.movementStartDeg,
      peakThresholdDeg: thresholds.targetAchievementDeg,
      restThresholdDeg: thresholds.restMaxDeg,
      trunkInclinationDeg: params.trunkInclinationDeg,
      elbowAngleDeg,
      movementDirection: params.movementDirection,
      activeSide: params.activeSide,
      accumulatedSweepDeg: Math.round(t.currentAngleDeg),
      elbowSweepDeg: 0,
      quadrantsVisited: 0,
      circularityRatio: 0,
      validatorRejectionReason: shownRejectionCode,
      attemptState: params.attemptState,
      validPeakObserved: shownTargetReached,
      directionReversals: params.directionReversals,
      transientPauseFrames: t.trackingGraceCount,
      completedRepCount: params.repCount,
      rejectedCount: params.rejectedCount,
      jointCoords: summarizeJointCoords(frame, params.activeSide),
      rehab246: {
        exerciseName: thresholds.exerciseName,
        attemptId: t.activeAttemptId ?? t.lastDecisionAttemptId,
        phase: t.phase,
        startAngleDeg: Math.round(t.startAngleDeg),
        peakAngleDeg: shownPeak,
        currentAngleDeg: Math.round(t.currentAngleDeg),
        targetAngleDeg: thresholds.targetAngleDeg,
        targetReached: shownTargetReached,
        returnDetected: shownReturnDetected,
        cycleCompleted: shownCycleCompleted,
        trackingQuality: t.trackingQuality,
        formScore: shownFormScore,
        decision: shownDecision,
        rejectionCode: shownRejectionCode,
        rejectionReason: shownRejectionReason,
        acceptedReps: params.repCount,
        rejectedAttempts: params.rejectedCount,
        targetReps,
      },
    };
  };

  // Helper for graceful tracking interruption handling (within grace period vs exceeded)
  const handleTrackingInterruption = (
    reasonCode: string,
    cueEn: string,
    cueUr: string,
    forceImmediateReset: boolean,
  ): RuleStepOutput => {
    const nextGrace = prevTracker.trackingGraceCount + 1;
    const exceededGrace =
      forceImmediateReset || nextGrace > thresholds.trackingGraceFrames;

    if (!exceededGrace) {
      // Pause safely within grace period WITHOUT wiping active attempt or reusing stale landmarks
      const pausedTracker: Rehab246RepTracker = {
        ...prevTracker,
        targetAngleDeg: thresholds.targetAngleDeg,
        trackingGraceCount: nextGrace,
        trackingGraceLimit: thresholds.trackingGraceFrames,
        trackingQuality: `GRACE(${nextGrace}/${thresholds.trackingGraceFrames})`,
      };
      const telemetry = buildRehab246Debug({
        tracker: pausedTracker,
        frameReliable: false,
        qualityGateReady: qualityStatus.isReady,
        qualityGateReason: cueEn,
        trunkInclinationDeg: null,
        movementDirection: 'none',
        activeSide: prevState.activeSide ?? 'left',
        repCount: prevState.repCount,
        rejectedCount: prevState.rejectedCount,
        attemptState: prevState.attemptState,
        liveFormScore: prevState.rehab246LiveFormScore ?? null,
        directionReversals: prevState.cycleTracker.directionReversals,
      });

      return {
        state: withSyncedExerciseCounts({
          ...prevState,
          isPausedByQualityGate: true,
          transientPauseFrames: nextGrace,
          activeCueEn: cueEn,
          activeCueUr: cueUr,
          rehab246Tracker: pausedTracker,
          cycleTracker: {
            ...prevState.cycleTracker,
            lastFrameTimestampMs: frame.timestampMs,
          },
          debugTelemetry: telemetry,
        }),
        completedRepetition: null,
      };
    }

    // Sustained tracking loss beyond grace period: abort pending attempt safely & require fresh READY posture
    const hadActiveAttempt =
      prevTracker.activeAttemptId !== null &&
      prevTracker.peakAngleDeg >= thresholds.meaningfulAttemptMinDeg;
    const abortedTracker: Rehab246RepTracker = {
      ...prevTracker,
      activeAttemptId: null,
      phase: 'IDLE',
      peakAngleDeg: 0,
      targetReached: false,
      returnDetected: false,
      cycleCompleted: false,
      trackingGraceCount: 0,
      trackingGraceLimit: thresholds.trackingGraceFrames,
      trackingQuality: `LOST(${reasonCode})`,
      activeLockedSide: null,
      violationStreakByCode: {},
      ...(hadActiveAttempt
        ? {
            lastDecision: 'INCOMPLETE' as Rehab246AttemptDecision,
            lastDecisionAttemptId: prevTracker.activeAttemptId,
            lastDecisionFormScore: null,
            lastRejectionCode: reasonCode,
            lastRejectionReason: `Tracking interrupted (${cueEn})`,
            lastPeakAngleDeg: prevTracker.peakAngleDeg,
            lastTargetReached: prevTracker.targetReached,
            lastReturnDetected: prevTracker.returnDetected,
            lastCycleCompleted: false,
          }
        : {}),
    };

    const telemetry = buildRehab246Debug({
      tracker: abortedTracker,
      frameReliable: false,
      qualityGateReady: qualityStatus.isReady,
      qualityGateReason: cueEn,
      trunkInclinationDeg: null,
      movementDirection: 'none',
      activeSide: prevState.activeSide ?? 'left',
      repCount: prevState.repCount,
      rejectedCount: prevState.rejectedCount,
      attemptState: 'IDLE',
      liveFormScore: null,
      directionReversals: 0,
    });

    return {
      state: withSyncedExerciseCounts({
        ...resetPendingRepetitionCycle(prevState, {
          isPausedByQualityGate: true,
          activeCueEn: cueEn,
          activeCueUr: cueUr,
        }),
        rehab246Tracker: abortedTracker,
        cycleTracker: {
          ...createInitialCyclicRepTracker(),
          lastFrameTimestampMs: frame.timestampMs,
        },
        debugTelemetry: telemetry,
      }),
      completedRepetition: null,
    };
  };

  // Multi-person unselected requires immediate safety pause/reset
  if (!qualityStatus.isReady) {
    const mustResetImmediately =
      qualityStatus.multiplePeopleDetected && !qualityStatus.patientSelected;
    const reasonCode = qualityStatus.trackingLost
      ? 'TRACKING_LOST'
      : 'QUALITY_GATE_NOT_READY';
    return handleTrackingInterruption(
      reasonCode,
      qualityStatus.guidanceMessageEn,
      qualityStatus.guidanceMessageUr,
      mustResetImmediately,
    );
  }

  // ===========================================================================
  // EXERCISE-SPECIFIC KINEMATIC MEASUREMENT & CALIBRATED SAFETY RULES
  // ===========================================================================
  let measuredExcursionDeg = 0;
  let detectedActiveSide: 'left' | 'right' | 'bilateral' =
    prevState.activeSide || 'left';
  let trunkInclinationDeg: number | null = null;
  let postureSample: Partial<Rehab246CyclePostureStats> = {};
  const candidateFrameViolations: MovementRuleViolation[] = [];
  const nextAttemptRepNo = prevState.repCount + 1;

  if (exercise.exercise_id === 6) {
    // Ex4: Standing Hip Abduction
    if (!workingSide) {
      const state = withSyncedExerciseCounts(resetPendingRepetitionCycle(prevState, {
        isPausedByQualityGate: true,
        activeCueEn: 'Confirm your prescribed working leg before starting.',
        activeCueUr: 'شروع سے پہلے اپنا مقررہ کام کرنے والا پاؤں منتخب کریں۔',
      }));
      return { state, completedRepetition: null };
    }
    const analysis = analyzeLegAbductionFrame(frame, {
      protocol: legAbductionProtocol,
      workingSide,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return handleTrackingInterruption(
        'LEG_ABD_OCCLUDED',
        'Required leg joints temporarily occluded — pausing assessment.',
        'ٹانگ کے اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
        false,
      );
    }

    // Lock active lifting side during an active cycle so leg angle never flips mid-return
    const rawSide: 'left' | 'right' =
      analysis.activeSide === 'right' ? 'right' : 'left';
    const isCycleActive =
      prevTracker.phase === 'MOVEMENT_STARTED' ||
      prevTracker.phase === 'TARGET_REACHED' ||
      prevTracker.phase === 'RETURNING';
    const lockedSide: 'left' | 'right' =
      isCycleActive &&
      (prevTracker.activeLockedSide === 'left' ||
        prevTracker.activeLockedSide === 'right')
        ? prevTracker.activeLockedSide
        : rawSide;

    detectedActiveSide = lockedSide;
    const hip = frame.joints[`${lockedSide}_hip`];
    const knee = frame.joints[`${lockedSide}_knee`];
    const ankle = frame.joints[`${lockedSide}_ankle`];
    // Use shared outward coronal-plane abduction calculation (single source of truth
    // across live overlay, analyzer, and counter; inward adduction clamps to 0°).
    const ankleAngleDeg = computeLegVerticalElevationDeg(frame, lockedSide);
    const thighAngleDeg = computeLegThighAbductionDeg(frame, lockedSide);
    // Straight-leg abduction has thighAngle === ankleAngle; using max ensures bent-knee
    // lifts still enter the cycle so they are properly caught and rejected with KNEE_BENT_INWARD.
    measuredExcursionDeg = Math.max(ankleAngleDeg, thighAngleDeg);

    const oppositeAbductionDeg = Number(analysis.compensationIndicators.oppositeLegElevationDeg ?? 0);
    if (
      measuredExcursionDeg < thresholds.movementStartDeg &&
      oppositeAbductionDeg >= thresholds.movementStartDeg
    ) {
      return {
        state: withSyncedExerciseCounts({
          ...prevState,
          activeSide: lockedSide,
          isPausedByQualityGate: true,
          activeCueEn: `SIDE_SWITCH_BLOCKED: lift your selected ${lockedSide.toUpperCase()} leg.`,
          activeCueUr: `SIDE_SWITCH_BLOCKED: اپنا منتخب کردہ ${lockedSide === 'left' ? 'بایاں' : 'دایاں'} پاؤں اٹھائیں۔`,
        }),
        completedRepetition: null,
      };
    }

    const liftingKneeDeg = calculateJointAngleDeg(hip, knee, ankle);
    const trunkLeanDeg = analysis.trunkInclinationDeg ?? 0;
    const pelvicTiltDeg = analysis.measurements.pelvic_tilt_deg ?? 0;
    trunkInclinationDeg = Math.round(trunkLeanDeg);

    postureSample = {
      maxTrunkLeanDeg: measuredExcursionDeg >= 16 ? trunkLeanDeg : 0,
      maxPelvicTiltDeg: measuredExcursionDeg >= 16 ? pelvicTiltDeg : 0,
      minLiftingKneeDeg: measuredExcursionDeg >= 16 ? liftingKneeDeg : 180,
    };

    if (measuredExcursionDeg >= 16 && liftingKneeDeg < 150) {
      candidateFrameViolations.push({
        code: 'KNEE_BENT_INWARD',
        title_en:
          lockedSide === 'right'
            ? 'Right knee bent during abduction'
            : 'Left knee bent during abduction',
        title_ur:
          lockedSide === 'right'
            ? 'ٹانگ اٹھاتے وقت دایاں گھٹنا مڑا ہوا'
            : 'ٹانگ اٹھاتے وقت بایاں گھٹنا مڑا ہوا',
        cue_en: 'Keep your lifting knee straight as you raise your leg sideways.',
        cue_ur: 'ٹانگ سائیڈ میں اٹھاتے ہوئے اپنا گھٹنا بالکل سیدھا رکھیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: liftingKneeDeg,
        target_angle_deg: 175,
        affectedJoints: [
          `${lockedSide}_hip`,
          `${lockedSide}_knee`,
          `${lockedSide}_ankle`,
        ],
        affectedBones: [
          [`${lockedSide}_hip`, `${lockedSide}_knee`],
          [`${lockedSide}_knee`, `${lockedSide}_ankle`],
        ],
      });
    }

    // Calibrated trunk-lean threshold (> 24°): allows natural 15-22° counterbalance tilt on high
    // 55-72° abductions while reliably catching genuine lateral torso lean.
    if (measuredExcursionDeg >= 16 && trunkLeanDeg > 24) {
      const dir = String(analysis.compensationIndicators.trunkLeanDirection ?? 'side');
      candidateFrameViolations.push({
        code: 'TRUNK_LEAN',
        title_en: `Trunk leaned ${dir} (${Math.round(trunkLeanDeg)}° > 24°)`,
        title_ur: `دھڑ ${dir === 'right' ? 'دائیں' : 'بائیں'} طرف جھک گیا`,
        cue_en: 'Keep your torso upright; avoid leaning away from the lifting leg.',
        cue_ur: 'دھڑ سیدھا رکھیں؛ ٹانگ اٹھاتے وقت مخالف طرف مت جھکیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: trunkLeanDeg,
        target_angle_deg: 0,
        affectedJoints: ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
        affectedBones: [
          ['left_shoulder', 'right_shoulder'],
          ['left_shoulder', 'left_hip'],
          ['right_shoulder', 'right_hip'],
          ['left_hip', 'right_hip'],
        ],
      });
    }

    if (measuredExcursionDeg >= 16 && pelvicTiltDeg > 18) {
      candidateFrameViolations.push({
        code: 'PELVIC_TILT',
        title_en: `Pelvis tilted during leg lift (${Math.round(pelvicTiltDeg)}° > 18°)`,
        title_ur: 'ٹانگ اٹھاتے وقت کولہوں کا توازن بگڑ گیا',
        cue_en: 'Keep your pelvis level; do not hike your hip upward.',
        cue_ur: 'کولہوں کو برابر رکھیں؛ کولہے کو اوپر کی طرف مت کھینچیں۔',
        severity: 'Mild',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: pelvicTiltDeg,
        target_angle_deg: 0,
        affectedJoints: ['left_hip', 'right_hip'],
        affectedBones: [['left_hip', 'right_hip']],
      });
    }
  } else if (exercise.exercise_id === 7) {
    // Ex6: Squat
    const analysis = analyzeSquatFrame(frame, {
      protocol: squatProtocol,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return handleTrackingInterruption(
        'SQUAT_OCCLUDED',
        'Required lower-body joints temporarily occluded — pausing assessment.',
        'نچلے جسم کے اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
        false,
      );
    }

    measuredExcursionDeg = analysis.primaryAngleDeg;
    detectedActiveSide = 'bilateral';
    const trunkDeg = analysis.trunkInclinationDeg ?? 0;
    const kneeValgusOffsetNorm = analysis.measurements.knee_valgus_offset_norm ?? 0;
    const kneeAsymDeg = analysis.leftRightAsymmetryDeg ?? 0;
    trunkInclinationDeg = Math.round(trunkDeg);

    postureSample = {
      maxTrunkLeanDeg: measuredExcursionDeg >= 24 ? trunkDeg : 0,
      maxKneeValgusNorm: measuredExcursionDeg >= 24 ? kneeValgusOffsetNorm : 0,
      maxKneeAsymmetryDeg: measuredExcursionDeg >= 30 ? kneeAsymDeg : 0,
    };

    // Calibrated squat trunk inclination (> 48°): accommodates natural 35-44° torso angle
    // during deep 90-135° bodyweight squats while rejecting excessive forward trunk collapse.
    if (measuredExcursionDeg >= 24 && trunkDeg > 48) {
      candidateFrameViolations.push({
        code: 'TRUNK_LEAN',
        title_en: `Excessive forward trunk lean (${Math.round(trunkDeg)}° > 48°)`,
        title_ur: 'دھڑ ضرورت سے زیادہ آگے جھک گیا',
        cue_en: 'Keep your chest upright; avoid leaning too far forward during the squat.',
        cue_ur: 'سینہ اوپر رکھیں؛ اسکواٹ کے دوران زیادہ آگے مت جھکیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: trunkDeg,
        target_angle_deg: 25,
        affectedJoints: ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
        affectedBones: [
          ['left_shoulder', 'left_hip'],
          ['right_shoulder', 'right_hip'],
          ['left_shoulder', 'right_shoulder'],
        ],
      });
    }

    if (measuredExcursionDeg >= 24 && kneeValgusOffsetNorm > 0.24) {
      candidateFrameViolations.push({
        code: 'KNEE_VALGUS',
        title_en: 'Knees caving inward (valgus)',
        title_ur: 'گھٹنے اندر کی طرف جھک رہے ہیں',
        cue_en: 'Keep your knees aligned over your toes; do not let them collapse inward.',
        cue_ur: 'گھٹنوں کو پنجوں کی سیدھ میں رکھیں، اندر کی طرف جھکنے مت دیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: Math.round(kneeValgusOffsetNorm * 100),
        target_angle_deg: 0,
        affectedJoints: [
          'left_hip',
          'left_knee',
          'left_ankle',
          'right_hip',
          'right_knee',
          'right_ankle',
        ],
        affectedBones: [
          ['left_hip', 'left_knee'],
          ['left_knee', 'left_ankle'],
          ['right_hip', 'right_knee'],
          ['right_knee', 'right_ankle'],
        ],
      });
    }

    // Frontal-only asymmetry check (squatAnalyzer zeroes asymmetry in side profile so far-leg
    // occlusion cannot cause false rejections).
    if (measuredExcursionDeg >= 30 && kneeAsymDeg > 28) {
      candidateFrameViolations.push({
        code: 'KNEE_ASYMMETRY',
        title_en: `Uneven weight shift between legs (${Math.round(kneeAsymDeg)}° > 28°)`,
        title_ur: 'دونوں ٹانگوں پر وزن غیر مساوی ہے',
        cue_en: 'Distribute your weight evenly between both legs.',
        cue_ur: 'دونوں ٹانگوں پر وزن برابر رکھیں۔',
        severity: 'Mild',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: kneeAsymDeg,
        target_angle_deg: 0,
        affectedJoints: ['left_knee', 'right_knee', 'left_hip', 'right_hip'],
        affectedBones: [
          ['left_hip', 'left_knee'],
          ['right_hip', 'right_knee'],
        ],
      });
    }
  } else {
    // Ex5: Forward Lunge (exercise_id === 9)
    const assignedLat = normalizeLateralitySelection(
      (exercise as { assignment?: { laterality?: string | null } }).assignment?.laterality,
    );
    const effectiveLungeSide: 'left' | 'right' | undefined =
      workingSide === 'left' || workingSide === 'right'
        ? workingSide
        : assignedLat === 'LEFT_ONLY'
          ? 'left'
          : assignedLat === 'RIGHT_ONLY'
            ? 'right'
            : undefined;

    if (!effectiveLungeSide) {
      const state = withSyncedExerciseCounts(resetPendingRepetitionCycle(prevState, {
        isPausedByQualityGate: true,
        activeCueEn: 'Confirm your prescribed lead leg before starting.',
        activeCueUr: 'شروع سے پہلے اپنا مقررہ اگلا پاؤں منتخب کریں۔',
      }));
      return { state, completedRepetition: null };
    }

    const analysis = analyzeForwardLungeFrame(frame, {
      protocol: forwardLungeProtocol,
      workingSide: effectiveLungeSide,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return handleTrackingInterruption(
        'LUNGE_OCCLUDED',
        'Required lunge joints temporarily occluded — pausing assessment.',
        'لنج کے اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
        false,
      );
    }

    // Strictly lock onto the therapist-prescribed anatomical leg across the entire repetition.
    // Never switch to the opposite leg mid-repetition even if the trailing knee bends deeper.
    const lockedFrontSide: 'left' | 'right' = effectiveLungeSide;
    detectedActiveSide = lockedFrontSide;

    const rawSelectedKneeInt = calculateJointAngleDeg(
      frame.joints[`${lockedFrontSide}_hip`],
      frame.joints[`${lockedFrontSide}_knee`],
      frame.joints[`${lockedFrontSide}_ankle`],
    );

    const prevLungeTrackerForAngle =
      prevState.forwardLungeTracker ?? createInitialForwardLungeTracker();
    const sameContinuousSide =
      prevLungeTrackerForAngle.lockedSide === lockedFrontSide &&
      prevTracker.trackingGraceCount === 0;
    const updatedRawHistory = sameContinuousSide
      ? [...prevLungeTrackerForAngle.recentRawKneeAngles.slice(-2), rawSelectedKneeInt]
      : [rawSelectedKneeInt];
    // Suppress 1-frame MediaPipe spikes on live >11fps streams while keeping sparse test frames exact
    const frontKneeInt =
      frameDeltaMs < 90 && updatedRawHistory.length >= 3
        ? medianOfRecentAngles(updatedRawHistory)
        : rawSelectedKneeInt;

    measuredExcursionDeg = Math.max(0, 180 - frontKneeInt);

    // Detect if the patient stepped forward with the WRONG (opposite) leg while leaving the
    // prescribed leg trailing behind.
    const oppositeSide: 'left' | 'right' = lockedFrontSide === 'left' ? 'right' : 'left';
    const oppositeLegVisible =
      !frame.joints[`${oppositeSide}_hip`]?.isMissing &&
      frame.joints[`${oppositeSide}_hip`].confidence >= 0.3 &&
      !frame.joints[`${oppositeSide}_knee`]?.isMissing &&
      frame.joints[`${oppositeSide}_knee`].confidence >= 0.3 &&
      !frame.joints[`${oppositeSide}_ankle`]?.isMissing &&
      frame.joints[`${oppositeSide}_ankle`].confidence >= 0.3;
    const selectedHipFlexDeg = Number(analysis.measurements.hip_flexion_angle_deg ?? 0);
    const oppositeHipFlexDeg = Number(
      analysis.compensationIndicators.oppositeHipFlexionDeg ?? 0,
    );
    const wrongLegForwardStep =
      oppositeLegVisible &&
      oppositeHipFlexDeg >= 35 &&
      oppositeHipFlexDeg - selectedHipFlexDeg >= 25;

    const lungeCycleAlreadyActive =
      prevLungeTrackerForAngle.lockedSide === lockedFrontSide &&
      (prevLungeTrackerForAngle.phase === 'LOWERING' ||
        prevLungeTrackerForAngle.phase === 'BOTTOM' ||
        prevLungeTrackerForAngle.phase === 'RISING');

    if (wrongLegForwardStep && !lungeCycleAlreadyActive) {
      return {
        state: withSyncedExerciseCounts({
          ...prevState,
          activeSide: lockedFrontSide,
          isPausedByQualityGate: true,
          activeCueEn: `SIDE_SWITCH_BLOCKED: step forward with your prescribed ${lockedFrontSide.toUpperCase()} leg.`,
          activeCueUr: `SIDE_SWITCH_BLOCKED: اپنا مقررہ ${lockedFrontSide === 'left' ? 'بایاں' : 'دایاں'} پاؤں آگے بڑھائیں۔`,
          forwardLungeTracker: {
            ...prevLungeTrackerForAngle,
            lockedSide: lockedFrontSide,
            currentKneeAngleDeg: frontKneeInt,
            recentRawKneeAngles: updatedRawHistory,
          },
        }),
        completedRepetition: null,
      };
    }

    if (wrongLegForwardStep && lungeCycleAlreadyActive) {
      candidateFrameViolations.push({
        code: 'WRONG_WORKING_LEG',
        title_en: `Stepped forward with ${oppositeSide} leg instead of prescribed ${lockedFrontSide} leg`,
        title_ur: 'مقررہ ٹانگ کے بجائے دوسری ٹانگ سے لنج کیا گیا',
        cue_en: `Step forward with your prescribed ${lockedFrontSide} leg.`,
        cue_ur: `اپنے مقررہ ${lockedFrontSide === 'left' ? 'بائیں' : 'دائیں'} پاؤں سے آگے قدم بڑھائیں۔`,
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: frontKneeInt,
        target_angle_deg: 90,
        affectedJoints: [
          `${lockedFrontSide}_hip`,
          `${lockedFrontSide}_knee`,
          `${lockedFrontSide}_ankle`,
        ],
        affectedBones: [
          [`${lockedFrontSide}_hip`, `${lockedFrontSide}_knee`],
          [`${lockedFrontSide}_knee`, `${lockedFrontSide}_ankle`],
        ],
      });
    }

    const trunkDeg = analysis.trunkInclinationDeg ?? 0;
    const kneeOverToeNorm = analysis.measurements.knee_over_toe_offset_norm ?? 0;
    trunkInclinationDeg = Math.round(trunkDeg);

    postureSample = {
      maxTrunkLeanDeg: measuredExcursionDeg >= 24 ? trunkDeg : 0,
      maxKneeOverToeNorm: measuredExcursionDeg >= 30 ? kneeOverToeNorm : 0,
    };

    if (measuredExcursionDeg >= 24 && trunkDeg > 30) {
      candidateFrameViolations.push({
        code: 'TRUNK_LEAN',
        title_en: `Excessive forward trunk lean (${Math.round(trunkDeg)}° > 30°)`,
        title_ur: 'دھڑ آگے کی طرف زیادہ جھک گیا',
        cue_en: 'Keep your torso tall and upright; avoid pitching forward over your front knee.',
        cue_ur: 'دھڑ سیدھا رکھیں؛ سامنے والے گھٹنے کے اوپر مت جھکیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: trunkDeg,
        target_angle_deg: 10,
        affectedJoints: ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
        affectedBones: [
          ['left_shoulder', 'left_hip'],
          ['right_shoulder', 'right_hip'],
        ],
      });
    }

    // Calibrated for ankle-at-heel landmark offset (~0.32 torsoHeight foot length):
    // flag genuine excessive front-knee travel far past toes without rejecting healthy 90-110° lunges.
    if (measuredExcursionDeg >= 35 && kneeOverToeNorm > 0.62) {
      candidateFrameViolations.push({
        code: 'KNEE_PAST_TOES',
        title_en: 'Front knee shifted far past toes',
        title_ur: 'سامنے والا گھٹنا پنجوں سے آگے نکل گیا',
        cue_en: 'Keep your front knee stacked near a 90° angle above your foot.',
        cue_ur: 'سامنے والے گھٹنے کو پاؤں کے اوپر تقریباً 90 درجے پر رکھیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: frontKneeInt,
        target_angle_deg: 90,
        affectedJoints: [
          `${lockedFrontSide}_hip`,
          `${lockedFrontSide}_knee`,
          `${lockedFrontSide}_ankle`,
        ],
        affectedBones: [
          [`${lockedFrontSide}_hip`, `${lockedFrontSide}_knee`],
          [`${lockedFrontSide}_knee`, `${lockedFrontSide}_ankle`],
        ],
      });
    }
  }

  // ===========================================================================
  // SUSTAINED VIOLATION FILTER (Prevents 1-frame 33ms glitches poisoning a rep)
  // At 30fps (dt ~33ms): require >= 4 consecutive frames (~130ms).
  // At sparse test cadences (dt >= 140ms): 1 frame already represents >= 140ms.
  // ===========================================================================
  const requiredViolationStreak = frameDeltaMs >= 140 ? 1 : 4;
  const nextStreaks: Record<string, number> = {};
  const confirmedFrameViolations: MovementRuleViolation[] = [];
  for (const v of candidateFrameViolations) {
    const streak = (prevTracker.violationStreakByCode[v.code] ?? 0) + 1;
    nextStreaks[v.code] = streak;
    if (streak >= requiredViolationStreak) {
      confirmedFrameViolations.push(v);
    }
  }

  const isCurrentlyActive =
    prevTracker.phase === 'MOVEMENT_STARTED' ||
    prevTracker.phase === 'TARGET_REACHED' ||
    prevTracker.phase === 'RETURNING';

  const updatedRepViolations = isCurrentlyActive
    ? [...prevState.currentRepViolations]
    : [];
  if (isCurrentlyActive) {
    for (const v of confirmedFrameViolations) {
      if (!updatedRepViolations.some(existing => existing.code === v.code)) {
        updatedRepViolations.push(v);
      }
    }
  }

  let nextPostureStats: Rehab246CyclePostureStats = isCurrentlyActive
    ? updateRehab246CyclePostureStats(
        prevState.rehab246PostureStats ?? createInitialRehab246CyclePostureStats(),
        postureSample,
      )
    : createInitialRehab246CyclePostureStats();

  // ===========================================================================
  // EXPLICIT REHAB24-6 REPETITION STATE MACHINE
  //   IDLE -> READY -> MOVEMENT_STARTED -> TARGET_REACHED -> RETURNING -> COMPLETED
  // ===========================================================================
  const nextTracker: Rehab246RepTracker = {
    ...prevTracker,
    targetAngleDeg: thresholds.targetAngleDeg,
    currentAngleDeg: measuredExcursionDeg,
    trackingGraceCount: 0,
    trackingGraceLimit: thresholds.trackingGraceFrames,
    trackingQuality: 'OK',
    violationStreakByCode: nextStreaks,
  };

  const nextCycleTracker: CyclicRepTracker = {
    ...prevState.cycleTracker,
    lastFrameTimestampMs: frame.timestampMs,
    lastExcursionDeg: measuredExcursionDeg,
  };

  let nextRepCount = prevState.repCount;
  let nextRejectedCount = prevState.rejectedCount || 0;
  let nextAttemptState = prevState.attemptState || 'IDLE';
  let allViolations = [...prevState.allViolations];
  let completedRepetition: CompletedRepetitionData | null = null;
  let nextLastRepTs = prevState.lastCompletedRepTimestampMs;

  const isWithinRepCooldown =
    typeof prevState.lastCompletedRepTimestampMs === 'number' &&
    frame.timestampMs - prevState.lastCompletedRepTimestampMs < MIN_REP_COOLDOWN_MS;

  // Transition COMPLETED -> READY automatically on the next frame
  if (nextTracker.phase === 'COMPLETED') {
    nextTracker.phase =
      measuredExcursionDeg <= thresholds.restMaxDeg ? 'READY' : 'IDLE';
    nextTracker.activeAttemptId = null;
    nextTracker.peakAngleDeg = 0;
    nextTracker.targetReached = false;
    nextTracker.returnDetected = false;
    nextTracker.cycleCompleted = false;
    nextTracker.activeLockedSide = null;
  }

  const finalizeCompletedAttempt = (
    attemptId: number,
    peakAngle: number,
    targetReachedFlag: boolean,
    returnDetectedFlag: boolean,
    cycleCompletedFlag: boolean,
    lungeAngles?: {
      minKneeAngleDeg: number;
      selectedKneeAngleDeg: number;
    },
  ) => {
    // Duplicate-terminalization guard: each attemptId can have AT MOST ONE terminal decision
    if (nextTracker.lastTerminalAttemptId === attemptId) {
      return;
    }

    const cycleDurationMs =
      nextCycleTracker.cycleStartTimestampMs !== null
        ? frame.timestampMs - nextCycleTracker.cycleStartTimestampMs
        : 0;
    if (isWithinRepCooldown || cycleDurationMs < thresholds.minCycleDurationMs) {
      // Too fast / within cooldown: discard noise quietly without altering counters
      nextTracker.phase =
        measuredExcursionDeg <= thresholds.restMaxDeg ? 'READY' : 'IDLE';
      nextTracker.activeAttemptId = null;
      nextTracker.peakAngleDeg = 0;
      nextTracker.targetReached = false;
      nextTracker.returnDetected = false;
      nextTracker.cycleCompleted = false;
      nextTracker.activeLockedSide = null;
      nextTracker.violationStreakByCode = {};
      return;
    }

    // Track erratic oscillations (>= 3 large reversals)
    const evalViolations = [...updatedRepViolations];
    if (nextCycleTracker.directionReversals >= 3) {
      if (!evalViolations.some(v => v.code === 'ERRATIC_MOVEMENT')) {
        evalViolations.push({
          code: 'ERRATIC_MOVEMENT',
          title_en: 'Erratic or unsteady movement pattern',
          title_ur: 'غیر مستحکم یا بے ترتیب حرکت',
          cue_en: 'Move smoothly in one steady movement and controlled return.',
          cue_ur: 'ایک متوازن حرکت میں اوپر جائیں اور آہستہ واپس آئیں۔',
          severity: 'Needs focus',
          set_no: prevState.currentSet,
          rep_no: nextAttemptRepNo,
          timestamp_ms: frame.timestampMs,
          measured_angle_deg: peakAngle,
          target_angle_deg: thresholds.targetAngleDeg,
          affectedJoints: [],
          affectedBones: [],
        });
      }
    }

    // Explicit 5-stage decision pipeline (A..E)
    const decisionRes = evaluateRehab246AttemptDecision({
      exerciseId: exercise.exercise_id,
      cycleCompleted: cycleCompletedFlag,
      targetReached: targetReachedFlag,
      landmarksReliable: true,
      peakAngleDeg: peakAngle,
      targetAngleDeg: thresholds.targetAngleDeg,
      postureStats: nextPostureStats,
      violations: evalViolations,
      directionReversals: nextCycleTracker.directionReversals,
    });

    nextTracker.lastTerminalAttemptId = attemptId;
    nextTracker.phase = 'COMPLETED';
    nextTracker.peakAngleDeg = peakAngle;
    if (lungeAngles) {
      nextTracker.minKneeAngleDeg = Math.round(lungeAngles.minKneeAngleDeg);
      nextTracker.selectedKneeAngleDeg = Math.round(lungeAngles.selectedKneeAngleDeg);
      nextTracker.lastMinKneeAngleDeg = Math.round(lungeAngles.minKneeAngleDeg);
    }
    nextTracker.targetReached = targetReachedFlag;
    nextTracker.returnDetected = returnDetectedFlag;
    nextTracker.cycleCompleted = cycleCompletedFlag;
    nextTracker.lastDecision = decisionRes.decision;
    nextTracker.lastDecisionAttemptId = attemptId;
    nextTracker.lastDecisionFormScore = decisionRes.formScore;
    nextTracker.lastRejectionCode = decisionRes.rejectionCode;
    nextTracker.lastRejectionReason = decisionRes.rejectionReasonEn;
    nextTracker.lastPeakAngleDeg = peakAngle;
    nextTracker.lastTargetReached = targetReachedFlag;
    nextTracker.lastReturnDetected = returnDetectedFlag;
    nextTracker.lastCycleCompleted = cycleCompletedFlag;
    nextTracker.violationStreakByCode = {};

    if (decisionRes.decision === 'ACCEPTED') {
      nextRepCount = Math.min(targetReps, prevState.repCount + 1);
      nextAttemptState = 'COMPLETED_ACCEPTED';
      completedRepetition = {
        repNo: nextRepCount,
        setNo: prevState.currentSet,
        attemptId,
        peakAngleDeg: Math.round(peakAngle),
        ...(lungeAngles
          ? {
              minKneeAngleDeg: Math.round(lungeAngles.minKneeAngleDeg),
              selectedKneeAngleDeg: Math.round(lungeAngles.selectedKneeAngleDeg),
            }
          : {}),
        workingSide: detectedActiveSide,
        targetAngleDeg: thresholds.targetAngleDeg,
        ruleFormScore: decisionRes.formScore,
        isAccepted: true,
        rejectionCode: 'NONE',
        violations: [],
      };
      nextLastRepTs = frame.timestampMs;
    } else {
      nextRejectedCount += 1;
      nextAttemptState = 'COMPLETED_REJECTED';

      if (evalViolations.length === 0) {
        evalViolations.push({
          code: decisionRes.rejectionCode,
          title_en: decisionRes.rejectionReasonEn,
          title_ur: decisionRes.rejectionReasonUr,
          cue_en:
            decisionRes.rejectionCode === 'TARGET_NOT_REACHED'
              ? `Move smoothly to reach your ${thresholds.targetAngleDeg}° target.`
              : `Reach your ${thresholds.targetAngleDeg}° target smoothly with clean posture for 90%+ form.`,
          cue_ur:
            decisionRes.rejectionCode === 'TARGET_NOT_REACHED'
              ? `اپنے ${thresholds.targetAngleDeg}° ہدف تک آہستہ حرکت کریں۔`
              : `90% یا زیادہ فارم کے لیے درست پوزیشن کے ساتھ ${thresholds.targetAngleDeg}° ہدف تک جائیں۔`,
          severity: 'Needs focus',
          set_no: prevState.currentSet,
          rep_no: nextAttemptRepNo,
          timestamp_ms: frame.timestampMs,
          measured_angle_deg: Math.round(peakAngle),
          target_angle_deg: thresholds.targetAngleDeg,
          affectedJoints: [],
          affectedBones: [],
        });
      }

      completedRepetition = {
        repNo: nextAttemptRepNo,
        setNo: prevState.currentSet,
        attemptId,
        peakAngleDeg: Math.round(peakAngle),
        ...(lungeAngles
          ? {
              minKneeAngleDeg: Math.round(lungeAngles.minKneeAngleDeg),
              selectedKneeAngleDeg: Math.round(lungeAngles.selectedKneeAngleDeg),
            }
          : {}),
        workingSide: detectedActiveSide,
        targetAngleDeg: thresholds.targetAngleDeg,
        ruleFormScore: decisionRes.formScore,
        isAccepted: false,
        rejectionCode: decisionRes.rejectionCode,
        rejectionReasonEn: decisionRes.rejectionReasonEn,
        rejectionReasonUr: decisionRes.rejectionReasonUr,
        violations: evalViolations,
      };
      allViolations = [...allViolations, ...evalViolations];
      nextLastRepTs = frame.timestampMs;
    }

    nextCycleTracker.hasValidatedStartPosition =
      measuredExcursionDeg <= thresholds.returnConfirmDeg;
    nextCycleTracker.validPeakObserved = false;
    nextCycleTracker.directionReversals = 0;
    nextCycleTracker.cycleStartTimestampMs = null;
    nextCycleTracker.cycleActiveSide = null;
    nextCycleTracker.frameCountInCycle = 0;
  };

  let nextForwardLungeTracker: ForwardLungeCycleTracker | undefined =
    prevState.forwardLungeTracker;

  if (exercise.exercise_id === 9) {
    // =========================================================================
    // DEDICATED FORWARD LUNGE LOWERING-AND-RISING STATE MACHINE
    //   UNINITIALIZED -> STANDING -> LOWERING -> BOTTOM -> RISING -> STANDING
    //   Operates strictly on the locked anatomical leg's interior knee angle
    //   (hip–knee–ankle: ~180° standing upright -> ~90° bent-knee lunge bottom)
    // =========================================================================
    const lockedLungeSide: 'left' | 'right' =
      detectedActiveSide === 'right' ? 'right' : 'left';
    const rawLungeAngle = calculateJointAngleDeg(
      frame.joints[`${lockedLungeSide}_hip`],
      frame.joints[`${lockedLungeSide}_knee`],
      frame.joints[`${lockedLungeSide}_ankle`],
    );
    const prevLungeBase =
      prevState.forwardLungeTracker ?? createInitialForwardLungeTracker();
    // Reset pending lunge cycle cleanly if the prescribed side switched between bilateral blocks
    const prevLunge: ForwardLungeCycleTracker =
      prevLungeBase.lockedSide !== null && prevLungeBase.lockedSide !== lockedLungeSide
        ? {
            ...createInitialForwardLungeTracker(),
            lockedSide: lockedLungeSide,
            lastCompletedMinKneeAngleDeg: prevLungeBase.lastCompletedMinKneeAngleDeg,
          }
        : prevLungeBase;

    const rawHistory =
      prevLunge.lockedSide === lockedLungeSide && prevTracker.trackingGraceCount === 0
        ? [...prevLunge.recentRawKneeAngles.slice(-2), rawLungeAngle]
        : [rawLungeAngle];
    const selectedKneeDeg =
      frameDeltaMs < 90 && rawHistory.length >= 3
        ? medianOfRecentAngles(rawHistory)
        : rawLungeAngle;

    const standingReadyMinKneeDeg = 180 - thresholds.restMaxDeg; // e.g. 160°
    const loweringStartMaxKneeDeg = 180 - thresholds.movementStartDeg; // e.g. 150°
    const targetBottomMaxKneeDeg = 180 - thresholds.targetAchievementDeg; // e.g. 99°
    const standingReturnMinKneeDeg = 180 - thresholds.returnConfirmDeg; // e.g. 156°
    const risingConfirmDeltaDeg = thresholds.returnDropDeg; // e.g. 12°

    const nextLunge: ForwardLungeCycleTracker = {
      ...prevLunge,
      lockedSide: lockedLungeSide,
      currentKneeAngleDeg: selectedKneeDeg,
      recentRawKneeAngles: rawHistory,
    };
    nextTracker.selectedKneeAngleDeg = Math.round(selectedKneeDeg);

    // If previous frame completed a cycle while already at upright return, ensure STANDING is armed
    // so consecutive valid lunges are never missed.
    if (
      prevTracker.phase === 'COMPLETED' &&
      nextLunge.phase !== 'LOWERING' &&
      nextLunge.phase !== 'BOTTOM' &&
      nextLunge.phase !== 'RISING'
    ) {
      nextLunge.phase =
        selectedKneeDeg >= standingReturnMinKneeDeg ? 'STANDING' : nextLunge.phase;
    }

    if (nextLunge.phase === 'UNINITIALIZED') {
      if (selectedKneeDeg >= standingReadyMinKneeDeg) {
        nextLunge.phase = 'STANDING';
        nextLunge.startKneeAngleDeg = selectedKneeDeg;
        nextLunge.minKneeAngleDeg = selectedKneeDeg;
        nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;
        nextLunge.loweringObserved = false;
        nextLunge.bottomReached = false;
        nextLunge.risingObserved = false;
        nextLunge.loweringFrames = 0;
        nextLunge.bottomFrames = 0;
        nextLunge.risingFrames = 0;

        nextTracker.phase = 'READY';
        nextTracker.startAngleDeg = Math.max(0, 180 - selectedKneeDeg);
        nextTracker.peakAngleDeg = 0;
        nextTracker.minKneeAngleDeg = Math.round(selectedKneeDeg);
        nextTracker.targetReached = false;
        nextTracker.returnDetected = false;
        nextTracker.cycleCompleted = false;
        nextCycleTracker.hasValidatedStartPosition = true;
      } else {
        nextTracker.phase = 'IDLE';
      }
    } else if (nextLunge.phase === 'STANDING') {
      if (selectedKneeDeg >= standingReadyMinKneeDeg) {
        nextLunge.startKneeAngleDeg = selectedKneeDeg;
        nextLunge.minKneeAngleDeg = selectedKneeDeg;
        nextTracker.phase = 'READY';
        nextTracker.startAngleDeg = Math.max(0, 180 - selectedKneeDeg);
        nextTracker.minKneeAngleDeg = Math.round(selectedKneeDeg);
        nextCycleTracker.hasValidatedStartPosition = true;
      } else if (selectedKneeDeg <= loweringStartMaxKneeDeg) {
        // Genuine lowering begins from a validated upright stance
        const newAttemptId = nextTracker.nextAttemptSeq;
        nextTracker.nextAttemptSeq = newAttemptId + 1;
        nextTracker.activeAttemptId = newAttemptId;
        nextTracker.phase = 'MOVEMENT_STARTED';
        nextTracker.peakAngleDeg = Math.max(0, 180 - selectedKneeDeg);
        nextTracker.minKneeAngleDeg = Math.round(selectedKneeDeg);
        nextTracker.targetReached = false;
        nextTracker.returnDetected = false;
        nextTracker.cycleCompleted = false;
        nextTracker.activeLockedSide = lockedLungeSide;
        nextAttemptState = 'IN_PROGRESS';

        nextLunge.phase = 'LOWERING';
        nextLunge.minKneeAngleDeg = selectedKneeDeg;
        nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;
        nextLunge.loweringObserved = true;
        nextLunge.bottomReached = false;
        nextLunge.risingObserved = false;
        nextLunge.loweringFrames = 1;
        nextLunge.bottomFrames = 0;
        nextLunge.risingFrames = 0;

        nextPostureStats = updateRehab246CyclePostureStats(
          createInitialRehab246CyclePostureStats(),
          postureSample,
        );
        nextCycleTracker.cycleStartTimestampMs = frame.timestampMs;
        nextCycleTracker.cycleActiveSide = lockedLungeSide;
        nextCycleTracker.concentricMaxDeg = Math.max(0, 180 - selectedKneeDeg);
        nextCycleTracker.eccentricMinDeg = Infinity;
        nextCycleTracker.directionReversals = 0;
        nextCycleTracker.frameCountInCycle = 1;
      } else {
        // Within standing hysteresis band (e.g. 151°–159°): stay armed in STANDING without false trigger
        nextTracker.phase = 'READY';
      }
    } else if (nextLunge.phase === 'LOWERING') {
      nextCycleTracker.frameCountInCycle += 1;
      nextLunge.loweringFrames += 1;
      nextLunge.minKneeAngleDeg = Math.min(nextLunge.minKneeAngleDeg, selectedKneeDeg);
      const peakExcursion = Math.max(0, 180 - nextLunge.minKneeAngleDeg);
      nextTracker.peakAngleDeg = peakExcursion;
      nextTracker.minKneeAngleDeg = Math.round(nextLunge.minKneeAngleDeg);

      if (peakExcursion > nextCycleTracker.concentricMaxDeg) {
        nextCycleTracker.concentricMaxDeg = peakExcursion;
      } else if (
        selectedKneeDeg < standingReturnMinKneeDeg &&
        selectedKneeDeg - nextLunge.minKneeAngleDeg >= 18
      ) {
        nextCycleTracker.directionReversals += 1;
        nextCycleTracker.concentricMaxDeg = Math.max(0, 180 - selectedKneeDeg);
      }

      if (selectedKneeDeg <= targetBottomMaxKneeDeg) {
        // Target bent-knee depth genuinely reached after entering LOWERING
        nextLunge.phase = 'BOTTOM';
        nextLunge.bottomReached = true;
        nextLunge.bottomFrames = 1;
        nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;

        nextTracker.phase = 'TARGET_REACHED';
        nextTracker.targetReached = true;
        nextCycleTracker.validPeakObserved = true;
      } else if (selectedKneeDeg >= standingReturnMinKneeDeg) {
        // Returned to upright standing WITHOUT reaching valid lunge depth
        const cycleDurationMs =
          nextCycleTracker.cycleStartTimestampMs !== null
            ? frame.timestampMs - nextCycleTracker.cycleStartTimestampMs
            : 0;
        const isMeaningfulShallowAttempt =
          peakExcursion >= thresholds.meaningfulAttemptMinDeg &&
          cycleDurationMs >= thresholds.minCycleDurationMs;

        const attemptedMinKnee = nextLunge.minKneeAngleDeg;
        // Re-arm STANDING cleanly
        nextLunge.phase = 'STANDING';
        nextLunge.startKneeAngleDeg = selectedKneeDeg;
        nextLunge.minKneeAngleDeg = selectedKneeDeg;
        nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;
        nextLunge.loweringObserved = false;
        nextLunge.bottomReached = false;
        nextLunge.risingObserved = false;
        nextLunge.loweringFrames = 0;
        nextLunge.bottomFrames = 0;
        nextLunge.risingFrames = 0;

        if (isMeaningfulShallowAttempt && nextTracker.activeAttemptId !== null) {
          finalizeCompletedAttempt(
            nextTracker.activeAttemptId,
            peakExcursion,
            false,
            true,
            true,
            {
              minKneeAngleDeg: attemptedMinKnee,
              selectedKneeAngleDeg: selectedKneeDeg,
            },
          );
        } else {
          // Minor knee bend or 1-frame spike: return quietly to READY without false/rejected count
          nextTracker.phase = 'READY';
          nextTracker.activeAttemptId = null;
          nextTracker.peakAngleDeg = 0;
          nextTracker.minKneeAngleDeg = Math.round(selectedKneeDeg);
          nextTracker.targetReached = false;
          nextTracker.returnDetected = false;
          nextTracker.cycleCompleted = false;
          nextTracker.activeLockedSide = null;
          nextTracker.violationStreakByCode = {};
          nextCycleTracker.cycleStartTimestampMs = null;
          nextCycleTracker.frameCountInCycle = 0;
          nextCycleTracker.directionReversals = 0;
        }
      } else {
        nextTracker.phase = 'MOVEMENT_STARTED';
      }
    } else if (nextLunge.phase === 'BOTTOM') {
      nextCycleTracker.frameCountInCycle += 1;
      nextLunge.bottomFrames += 1;
      nextLunge.minKneeAngleDeg = Math.min(nextLunge.minKneeAngleDeg, selectedKneeDeg);
      const peakExcursion = Math.max(0, 180 - nextLunge.minKneeAngleDeg);
      nextTracker.peakAngleDeg = peakExcursion;
      nextTracker.minKneeAngleDeg = Math.round(nextLunge.minKneeAngleDeg);
      nextTracker.targetReached = true;
      nextCycleTracker.validPeakObserved = true;

      const risenFromBottom =
        selectedKneeDeg - nextLunge.minKneeAngleDeg >= risingConfirmDeltaDeg ||
        selectedKneeDeg > targetBottomMaxKneeDeg + 6;

      if (risenFromBottom && selectedKneeDeg < standingReturnMinKneeDeg) {
        // Genuine rising phase detected on the way back up
        nextLunge.phase = 'RISING';
        nextLunge.risingObserved = true;
        nextLunge.risingFrames = 1;
        nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;

        nextTracker.phase = 'RETURNING';
        nextTracker.returnDetected = true;
        nextCycleTracker.eccentricMinDeg = Math.max(0, 180 - selectedKneeDeg);
      } else if (risenFromBottom && selectedKneeDeg >= standingReturnMinKneeDeg) {
        // Guard against single-frame teleport from bottom straight to standing without a rising sample:
        // discard single-frame bottom spikes, or require genuine sustained bottom (>= 2 bottom frames at coarse cadence)
        if (nextLunge.bottomFrames >= 2 && frameDeltaMs >= 180 && nextTracker.activeAttemptId !== null) {
          const achievedMinKnee = nextLunge.minKneeAngleDeg;
          nextLunge.lastCompletedMinKneeAngleDeg = Math.round(achievedMinKnee);
          nextLunge.phase = 'STANDING';
          nextLunge.startKneeAngleDeg = selectedKneeDeg;
          nextLunge.minKneeAngleDeg = selectedKneeDeg;
          nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;
          nextLunge.loweringObserved = false;
          nextLunge.bottomReached = false;
          nextLunge.risingObserved = false;
          nextLunge.loweringFrames = 0;
          nextLunge.bottomFrames = 0;
          nextLunge.risingFrames = 0;

          finalizeCompletedAttempt(
            nextTracker.activeAttemptId,
            peakExcursion,
            true,
            true,
            true,
            {
              minKneeAngleDeg: achievedMinKnee,
              selectedKneeAngleDeg: selectedKneeDeg,
            },
          );
        } else {
          // Single-frame bottom spike jumping straight back to standing without rising: discard safely
          nextLunge.phase = 'STANDING';
          nextLunge.startKneeAngleDeg = selectedKneeDeg;
          nextLunge.minKneeAngleDeg = selectedKneeDeg;
          nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;
          nextLunge.loweringObserved = false;
          nextLunge.bottomReached = false;
          nextLunge.risingObserved = false;
          nextLunge.loweringFrames = 0;
          nextLunge.bottomFrames = 0;
          nextLunge.risingFrames = 0;

          nextTracker.phase = 'READY';
          nextTracker.activeAttemptId = null;
          nextTracker.peakAngleDeg = 0;
          nextTracker.minKneeAngleDeg = Math.round(selectedKneeDeg);
          nextTracker.targetReached = false;
          nextTracker.returnDetected = false;
          nextTracker.cycleCompleted = false;
          nextTracker.activeLockedSide = null;
          nextTracker.violationStreakByCode = {};
          nextCycleTracker.cycleStartTimestampMs = null;
          nextCycleTracker.frameCountInCycle = 0;
          nextCycleTracker.directionReversals = 0;
        }
      } else {
        // Holding at the bottom of the lunge: never increments reps while down
        nextTracker.phase = 'TARGET_REACHED';
      }
    } else if (nextLunge.phase === 'RISING') {
      nextCycleTracker.frameCountInCycle += 1;
      nextLunge.risingFrames += 1;
      nextLunge.minKneeAngleDeg = Math.min(nextLunge.minKneeAngleDeg, selectedKneeDeg);
      const peakExcursion = Math.max(0, 180 - nextLunge.minKneeAngleDeg);
      nextTracker.peakAngleDeg = peakExcursion;
      nextTracker.minKneeAngleDeg = Math.round(nextLunge.minKneeAngleDeg);
      nextTracker.returnDetected = true;

      if (selectedKneeDeg > nextLunge.maxRiseKneeAngleDeg) {
        nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;
        nextCycleTracker.eccentricMinDeg = Math.max(0, 180 - selectedKneeDeg);
      } else if (nextLunge.maxRiseKneeAngleDeg - selectedKneeDeg >= 18) {
        // Mid-ascent downward bounce before full standing extension: stay in SAME single cycle
        nextCycleTracker.directionReversals += 1;
        nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;
        nextCycleTracker.eccentricMinDeg = Math.max(0, 180 - selectedKneeDeg);
      }

      if (
        selectedKneeDeg >= standingReturnMinKneeDeg &&
        nextLunge.loweringObserved &&
        nextLunge.bottomReached &&
        nextLunge.risingObserved
      ) {
        const achievedMinKnee = nextLunge.minKneeAngleDeg;
        nextLunge.lastCompletedMinKneeAngleDeg = Math.round(achievedMinKnee);
        // Immediately re-arm STANDING so the next valid lowering-and-rising cycle is never missed
        nextLunge.phase = 'STANDING';
        nextLunge.startKneeAngleDeg = selectedKneeDeg;
        nextLunge.minKneeAngleDeg = selectedKneeDeg;
        nextLunge.maxRiseKneeAngleDeg = selectedKneeDeg;
        nextLunge.loweringObserved = false;
        nextLunge.bottomReached = false;
        nextLunge.risingObserved = false;
        nextLunge.loweringFrames = 0;
        nextLunge.bottomFrames = 0;
        nextLunge.risingFrames = 0;

        if (nextTracker.activeAttemptId !== null) {
          finalizeCompletedAttempt(
            nextTracker.activeAttemptId,
            peakExcursion,
            true,
            true,
            true,
            {
              minKneeAngleDeg: achievedMinKnee,
              selectedKneeAngleDeg: selectedKneeDeg,
            },
          );
        }
      } else {
        nextTracker.phase = 'RETURNING';
      }
    }

    nextForwardLungeTracker = nextLunge;
  } else if (nextTracker.phase === 'IDLE') {
    if (measuredExcursionDeg <= thresholds.restMaxDeg) {
      nextTracker.phase = 'READY';
      nextTracker.startAngleDeg = measuredExcursionDeg;
      nextTracker.peakAngleDeg = 0;
      nextTracker.targetReached = false;
      nextTracker.returnDetected = false;
      nextTracker.cycleCompleted = false;
      nextCycleTracker.hasValidatedStartPosition = true;
    }
  } else if (nextTracker.phase === 'READY') {
    if (measuredExcursionDeg <= thresholds.restMaxDeg) {
      nextTracker.startAngleDeg = measuredExcursionDeg;
      nextCycleTracker.hasValidatedStartPosition = true;
    } else if (measuredExcursionDeg >= thresholds.movementStartDeg) {
      // Begin new unique attempt
      const newAttemptId = nextTracker.nextAttemptSeq;
      nextTracker.nextAttemptSeq = newAttemptId + 1;
      nextTracker.activeAttemptId = newAttemptId;
      nextTracker.phase = 'MOVEMENT_STARTED';
      nextTracker.peakAngleDeg = measuredExcursionDeg;
      nextTracker.targetReached = false;
      nextTracker.returnDetected = false;
      nextTracker.cycleCompleted = false;
      nextTracker.activeLockedSide = detectedActiveSide;
      nextAttemptState = 'IN_PROGRESS';

      nextPostureStats = updateRehab246CyclePostureStats(
        createInitialRehab246CyclePostureStats(),
        postureSample,
      );
      nextCycleTracker.cycleStartTimestampMs = frame.timestampMs;
      nextCycleTracker.cycleActiveSide = detectedActiveSide;
      nextCycleTracker.concentricMaxDeg = measuredExcursionDeg;
      nextCycleTracker.eccentricMinDeg = Infinity;
      nextCycleTracker.directionReversals = 0;
      nextCycleTracker.frameCountInCycle = 1;

      if (measuredExcursionDeg >= thresholds.targetAchievementDeg) {
        nextTracker.phase = 'TARGET_REACHED';
        nextTracker.targetReached = true;
        nextCycleTracker.validPeakObserved = true;
      }
    }
  } else if (nextTracker.phase === 'MOVEMENT_STARTED') {
    nextCycleTracker.frameCountInCycle += 1;
    nextTracker.peakAngleDeg = Math.max(
      nextTracker.peakAngleDeg,
      measuredExcursionDeg,
    );

    if (measuredExcursionDeg > nextCycleTracker.concentricMaxDeg) {
      nextCycleTracker.concentricMaxDeg = measuredExcursionDeg;
    } else if (
      measuredExcursionDeg > thresholds.returnConfirmDeg &&
      nextCycleTracker.concentricMaxDeg - measuredExcursionDeg >= 18
    ) {
      nextCycleTracker.directionReversals += 1;
      nextCycleTracker.concentricMaxDeg = measuredExcursionDeg;
    }

    if (measuredExcursionDeg >= thresholds.targetAchievementDeg) {
      nextTracker.phase = 'TARGET_REACHED';
      nextTracker.targetReached = true;
      nextCycleTracker.validPeakObserved = true;
    } else if (measuredExcursionDeg <= thresholds.returnConfirmDeg) {
      // Returned to starting range without reaching target ROM
      const cycleDurationMs =
        nextCycleTracker.cycleStartTimestampMs !== null
          ? frame.timestampMs - nextCycleTracker.cycleStartTimestampMs
          : 0;
      const isMeaningfulShallowAttempt =
        nextTracker.peakAngleDeg >= thresholds.meaningfulAttemptMinDeg &&
        cycleDurationMs >= thresholds.minCycleDurationMs;

      if (isMeaningfulShallowAttempt && nextTracker.activeAttemptId !== null) {
        finalizeCompletedAttempt(
          nextTracker.activeAttemptId,
          nextTracker.peakAngleDeg,
          false,
          true,
          true,
        );
      } else {
        // Micro-jitter below meaningful attempt threshold: return quietly to READY without inflating retry counter
        nextTracker.phase = 'READY';
        nextTracker.activeAttemptId = null;
        nextTracker.peakAngleDeg = 0;
        nextTracker.targetReached = false;
        nextTracker.returnDetected = false;
        nextTracker.cycleCompleted = false;
        nextTracker.activeLockedSide = null;
        nextTracker.violationStreakByCode = {};
        nextCycleTracker.cycleStartTimestampMs = null;
        nextCycleTracker.frameCountInCycle = 0;
        nextCycleTracker.directionReversals = 0;
      }
    }
  } else if (nextTracker.phase === 'TARGET_REACHED') {
    nextCycleTracker.frameCountInCycle += 1;
    nextTracker.peakAngleDeg = Math.max(
      nextTracker.peakAngleDeg,
      measuredExcursionDeg,
    );
    nextTracker.targetReached = true;
    nextCycleTracker.validPeakObserved = true;

    if (measuredExcursionDeg <= thresholds.returnConfirmDeg) {
      // Fast direct return to starting range
      nextTracker.returnDetected = true;
      if (nextTracker.activeAttemptId !== null) {
        finalizeCompletedAttempt(
          nextTracker.activeAttemptId,
          nextTracker.peakAngleDeg,
          true,
          true,
          true,
        );
      }
    } else if (
      nextTracker.peakAngleDeg - measuredExcursionDeg >= thresholds.returnDropDeg ||
      measuredExcursionDeg < thresholds.targetAchievementDeg - 6
    ) {
      nextTracker.phase = 'RETURNING';
      nextTracker.returnDetected = true;
      nextCycleTracker.eccentricMinDeg = measuredExcursionDeg;
    }
  } else if (nextTracker.phase === 'RETURNING') {
    nextCycleTracker.frameCountInCycle += 1;
    nextTracker.returnDetected = true;

    if (measuredExcursionDeg < nextCycleTracker.eccentricMinDeg) {
      nextCycleTracker.eccentricMinDeg = measuredExcursionDeg;
    } else if (measuredExcursionDeg - nextCycleTracker.eccentricMinDeg >= 18) {
      nextCycleTracker.directionReversals += 1;
      nextCycleTracker.eccentricMinDeg = measuredExcursionDeg;
    }

    if (measuredExcursionDeg <= thresholds.returnConfirmDeg) {
      if (nextTracker.activeAttemptId !== null) {
        finalizeCompletedAttempt(
          nextTracker.activeAttemptId,
          nextTracker.peakAngleDeg,
          nextTracker.targetReached,
          true,
          true,
        );
      }
    }
  }

  // ===========================================================================
  // LIVE FORM SCORE & BILINGUAL COACHING CUES
  // ===========================================================================
  const isNowActive =
    nextTracker.phase === 'MOVEMENT_STARTED' ||
    nextTracker.phase === 'TARGET_REACHED' ||
    nextTracker.phase === 'RETURNING';

  const completedRepRef = completedRepetition as CompletedRepetitionData | null;
  const nextLiveFormScore: number | null = completedRepRef
    ? completedRepRef.ruleFormScore
    : isNowActive
      ? computeRehab246LiveFormScore({
          exerciseId: exercise.exercise_id,
          postureStats: nextPostureStats,
          activeViolations: confirmedFrameViolations,
          cycleViolations: updatedRepViolations,
          directionReversals: nextCycleTracker.directionReversals,
        })
      : null;

  let activeCueEn = 'Stand steady — ready when you are.';
  let activeCueUr = 'متوازن رہیں — جب تیار ہوں حرکت شروع کریں۔';

  if (nextRepCount >= targetReps) {
    activeCueEn = 'Target completed! Great job.';
    activeCueUr = 'ہدف مکمل ہو گیا! شاندار کارکردگی۔';
  } else if (confirmedFrameViolations.length > 0) {
    activeCueEn = confirmedFrameViolations[0].cue_en;
    activeCueUr = confirmedFrameViolations[0].cue_ur;
  } else if (completedRepRef && !completedRepRef.isAccepted) {
    const reasonCueEn =
      completedRepRef.violations[0]?.cue_en || 'Please maintain correct form.';
    const reasonCueUr =
      completedRepRef.violations[0]?.cue_ur || 'براہ کرم صحیح فارم برقرار رکھیں۔';
    activeCueEn = `Attempt not counted: ${reasonCueEn}`;
    activeCueUr = `کوشش شمار نہیں ہوئی: ${reasonCueUr}`;
  } else if (completedRepRef && completedRepRef.isAccepted) {
    activeCueEn = 'Great repetition! Form was smooth and controlled.';
    activeCueUr = 'بہترین! حرکت متوازن اور درست تھی۔';
  } else if (nextTracker.phase === 'IDLE') {
    activeCueEn = 'Stand upright in the starting position to begin.';
    activeCueUr = 'شروع کرنے کے لیے ابتدائی پوزیشن میں سیدھے کھڑے ہوں۔';
  } else if (nextTracker.phase === 'MOVEMENT_STARTED') {
    if (exercise.exercise_id === 6) {
      activeCueEn = `Lift your straight leg smoothly out to the side (${measuredExcursionDeg}° / ${thresholds.targetAngleDeg}°).`;
      activeCueUr = `سیدھی ٹانگ کو آہستہ سائیڈ میں اٹھائیں (${measuredExcursionDeg}° / ${thresholds.targetAngleDeg}°)۔`;
    } else if (exercise.exercise_id === 7) {
      activeCueEn = `Lower smoothly into your squat (${measuredExcursionDeg}° / ${thresholds.targetAngleDeg}°).`;
      activeCueUr = `آہستہ سے اسکواٹ میں نیچے بیٹھیں (${measuredExcursionDeg}° / ${thresholds.targetAngleDeg}°)۔`;
    } else {
      activeCueEn = `Lower your back knee with front knee near 90° (${measuredExcursionDeg}° / ${thresholds.targetAngleDeg}°).`;
      activeCueUr = `سامنے کا گھٹنا 90 درجے پر رکھتے ہوئے نیچے جائیں (${measuredExcursionDeg}° / ${thresholds.targetAngleDeg}°)۔`;
    }
  } else if (nextTracker.phase === 'TARGET_REACHED') {
    activeCueEn = 'Target reached — hold briefly and return slowly.';
    activeCueUr = 'ہدف مکمل ہوا — تھوڑا رکیں اور آہستہ واپس آئیں۔';
  } else if (nextTracker.phase === 'RETURNING') {
    if (exercise.exercise_id === 6) {
      activeCueEn = 'Lower your leg slowly back to the starting stance.';
      activeCueUr = 'ٹانگ کو آہستہ سے واپس ابتدائی پوزیشن پر لائیں۔';
    } else {
      activeCueEn = 'Push smoothly back up to a balanced upright stance.';
      activeCueUr = 'توازن کے ساتھ آہستہ واپس سیدھے کھڑے ہو جائیں۔';
    }
  }

  const angleDelta = measuredExcursionDeg - prevState.lastMeasuredAngleDeg;
  const movementDirection: RuleDebugTelemetry['movementDirection'] =
    angleDelta > 1.5 ? 'increasing' : angleDelta < -1.5 ? 'decreasing' : 'steady';

  const telemetry = buildRehab246Debug({
    tracker: nextTracker,
    frameReliable: true,
    qualityGateReady: qualityStatus.isReady,
    qualityGateReason: 'OK',
    trunkInclinationDeg,
    movementDirection,
    activeSide: detectedActiveSide,
    repCount: nextRepCount,
    rejectedCount: nextRejectedCount,
    attemptState: nextAttemptState,
    liveFormScore: nextLiveFormScore,
    directionReversals: nextCycleTracker.directionReversals,
  });

  return {
    state: withSyncedExerciseCounts({
      ...prevState,
      phase: mapRehab246PhaseToLegacyPhase(nextTracker.phase),
      repCount: nextRepCount,
      rejectedCount: nextRejectedCount,
      attemptState: nextAttemptState,
      currentSet: prevState.currentSet,
      currentRepPeakAngleDeg: isNowActive ? nextTracker.peakAngleDeg : 0,
      currentRepViolations: isNowActive ? updatedRepViolations : [],
      allViolations,
      lastMeasuredAngleDeg: measuredExcursionDeg,
      activeCueEn,
      activeCueUr,
      isPausedByQualityGate: false,
      transientPauseFrames: 0,
      activeViolations: confirmedFrameViolations,
      activeSide: detectedActiveSide,
      lastCompletedRepTimestampMs: nextLastRepTs,
      cycleTracker: nextCycleTracker,
      rehab246PostureStats: isNowActive
        ? nextPostureStats
        : createInitialRehab246CyclePostureStats(),
      rehab246LiveFormScore: nextLiveFormScore,
      rehab246Tracker: nextTracker,
      ...(nextForwardLungeTracker
        ? { forwardLungeTracker: nextForwardLungeTracker }
        : {}),
      debugTelemetry: telemetry,
    }),
    completedRepetition,
  };
}

/**
 * Evaluates a single normalized pose frame using strict exercise-specific kinematics
 * and repetition-cycle validation.
 *
 * Strictly enforces that incorrect movements, incomplete cycles, wrong directions,
 * unrelated exercise motions, tracking interruptions, and exercise switches NEVER
 * increment the accepted repetition count.
 */
export function processFrameWithRuleEngine(
  rawPrevState: RuleEngineState,
  frame: NormalizedPoseFrame,
  exercise: ExerciseDefinition,
  therapistTargetRangeDeg: number,
  qualityStatus: CaptureQualityStatus,
  targetReps: number = 12,
  options?: {
    rehab246GraceFrames?: number;
    workingSide?: 'left' | 'right' | 'bilateral' | null;
  },
): RuleStepOutput {
  const prevState = ensureExerciseScopedState(rawPrevState, exercise.exercise_id);

  // Check if prescribed repetition limit has already been met for this exercise
  if (prevState.repCount >= targetReps) {
    return {
      state: withSyncedExerciseCounts({
        ...resetPendingRepetitionCycle(prevState, {
          isPausedByQualityGate: false,
          activeCueEn: 'Target completed! Great job.',
          activeCueUr: 'ہدف مکمل ہو گیا! شاندار کارکردگی۔',
        }),
      }),
      completedRepetition: null,
    };
  }

  // Dedicated authoritative state machine for the three REHAB24-6 exercises (Ex4 #6, Ex6 #7, Ex5 #9)
  if (isRehab246AppExercise(exercise.exercise_id)) {
    return processRehab246ExerciseFrame(
      prevState,
      frame,
      exercise,
      therapistTargetRangeDeg,
      qualityStatus,
      targetReps,
      options?.rehab246GraceFrames,
      options?.workingSide === 'left' || options?.workingSide === 'right'
        ? options.workingSide
        : undefined,
    );
  }

  const workingSide = options?.workingSide ?? undefined;
  const requiresSide = getExerciseLateralityPolicy(exercise.exercise_id).mode === 'single-limb';
  if (requiresSide && (!workingSide || workingSide === 'bilateral')) {
    return {
      state: withSyncedExerciseCounts(resetPendingRepetitionCycle(prevState, {
        isPausedByQualityGate: true,
        activeCueEn: 'Confirm your prescribed working side before starting.',
        activeCueUr: 'شروع سے پہلے اپنا مقررہ کام کرنے والا رخ منتخب کریں۔',
      })),
      completedRepetition: null,
    };
  }

  // Requirement: Pause and RESET pending repetition cycle on genuine tracking loss or prolonged occlusion.
  // Brief 1..6 frame framing/confidence blips pause without wiping an active cycle.
  // Already completed valid repetitions are always preserved.
  if (!qualityStatus.isReady) {
    const isGenuineTrackingLoss =
      qualityStatus.trackingLost ||
      qualityStatus.prolongedGapDetected ||
      (qualityStatus.multiplePeopleDetected && !qualityStatus.patientSelected);
    return {
      state: buildPausedOrResetState({
        prevState,
        frame,
        exercise,
        qualityStatus,
        reason: isGenuineTrackingLoss ? 'TRACKING_LOST' : 'QUALITY_GATE_NOT_READY',
        cueEn: qualityStatus.guidanceMessageEn,
        cueUr: qualityStatus.guidanceMessageUr,
        forceReset: isGenuineTrackingLoss,
      }),
      completedRepetition: null,
    };
  }

  // Ignore duplicate or out-of-order timestamps to prevent duplicate counts on repeated frames
  if (
    prevState.cycleTracker.lastFrameTimestampMs !== null &&
    frame.timestampMs <= prevState.cycleTracker.lastFrameTimestampMs
  ) {
    return {
      state: withSyncedExerciseCounts(prevState),
      completedRepetition: null,
    };
  }

  const targetDeg =
    therapistTargetRangeDeg > 0
      ? therapistTargetRangeDeg
      : exercise.default_target_range;

  const nextAttemptRepNo = prevState.repCount + 1;
  const isWithinRepCooldown =
    typeof prevState.lastCompletedRepTimestampMs === 'number' &&
    frame.timestampMs - prevState.lastCompletedRepTimestampMs < MIN_REP_COOLDOWN_MS;

  // =========================================================================
  // SPECIALIZED CIRCULAR VALIDATOR: SHOULDER CIRCUMDUCTION (exercise_id === 3)
  // =========================================================================
  if (exercise.exercise_id === 3) {
    const analysis = analyzeShoulderCircumductionFrame(frame, {
      protocol: shoulderCircumductionProtocol,
      workingSide,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return {
        state: buildPausedOrResetState({
          prevState,
          frame,
          exercise,
          qualityStatus,
          reason: `CIRC_UNRELIABLE:${analysis.missingJoints.join(',') || analysis.lowConfidenceJoints.join(',')}`,
          cueEn: 'Required joints temporarily occluded — pausing assessment.',
          cueUr: 'اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
          forceReset: false,
        }),
        completedRepetition: null,
      };
    }

    const circStep = evaluateShoulderCircumductionStep({
      prevTracker: prevState.circumductionTracker,
      frame,
      analysis,
      setNo: prevState.currentSet,
      repNo: nextAttemptRepNo,
      isWithinRepCooldown,
    });

    // NOTE (PR #3 merge): upstream's inline circumduction posture checks (shoulder hiking / trunk sway)
    // are superseded by evaluateShoulderCircumductionStep (SC_SHOULDER_SHRUG / SC_TRUNK_SWAY).

    let nextPhase: MovementPhase = prevState.phase;
    let nextAttemptState = prevState.attemptState || 'IDLE';
    let nextRepCount = prevState.repCount;
    let nextRejectedCount = prevState.rejectedCount || 0;
    let allViolations = [...prevState.allViolations];
    let completedRepetition: CompletedRepetitionData | null = null;
    let lastRepTs = prevState.lastCompletedRepTimestampMs;

    if (circStep.outcome === 'accepted') {
      nextRepCount = Math.min(targetReps, prevState.repCount + 1);
      nextAttemptState = 'COMPLETED_ACCEPTED';
      completedRepetition = {
        repNo: nextRepCount,
        setNo: prevState.currentSet,
        peakAngleDeg: Math.round(circStep.sweepDeg),
        targetAngleDeg: 360,
        ruleFormScore: 95,
        isAccepted: true,
        violations: [],
      };
      nextPhase = 'REST';
      lastRepTs = frame.timestampMs;
    } else if (circStep.outcome === 'rejected' && circStep.rejectionViolation) {
      nextRejectedCount += 1;
      nextAttemptState = 'COMPLETED_REJECTED';
      completedRepetition = {
        repNo: nextAttemptRepNo,
        setNo: prevState.currentSet,
        peakAngleDeg: Math.round(circStep.sweepDeg),
        targetAngleDeg: 360,
        ruleFormScore: 50,
        isAccepted: false,
        rejectionReasonEn: circStep.rejectionViolation.title_en,
        rejectionReasonUr: circStep.rejectionViolation.title_ur,
        violations: [circStep.rejectionViolation],
      };
      allViolations = [...allViolations, circStep.rejectionViolation];
      nextPhase = 'REST';
      lastRepTs = frame.timestampMs;
    } else if (circStep.sweepDeg >= 270) {
      nextPhase = 'ECCENTRIC';
      nextAttemptState = 'IN_PROGRESS';
    } else if (circStep.sweepDeg >= 180) {
      nextPhase = 'PEAK';
      nextAttemptState = 'IN_PROGRESS';
    } else if (circStep.sweepDeg >= 60) {
      nextPhase = 'CONCENTRIC';
      nextAttemptState = 'IN_PROGRESS';
    } else {
      nextPhase = 'REST';
      if (nextAttemptState !== 'COMPLETED_ACCEPTED' && nextAttemptState !== 'COMPLETED_REJECTED') {
        nextAttemptState = 'IDLE';
      }
    }

    let activeCueEn = 'Start circular movement — trace a smooth full shoulder circle.';
    let activeCueUr = 'گول حرکت شروع کریں — ایک ہی سمت میں کندھے کا مکمل دائرہ بنائیں۔';

    if (nextRepCount >= targetReps) {
      activeCueEn = 'Target completed! Great job.';
      activeCueUr = 'ہدف مکمل ہو گیا! شاندار کارکردگی۔';
    } else if (circStep.activeViolations.length > 0) {
      activeCueEn = circStep.activeViolations[0].cue_en;
      activeCueUr = circStep.activeViolations[0].cue_ur;
    } else if (completedRepetition && !completedRepetition.isAccepted) {
      activeCueEn = `Attempt not counted: ${completedRepetition.violations[0]?.cue_en ?? 'Complete a full controlled shoulder circle.'}`;
      activeCueUr = `کوشش شمار نہیں ہوئی: ${completedRepetition.violations[0]?.cue_ur ?? 'کندھے کا مکمل اور متوازن دائرہ بنائیں۔'}`;
    } else if (completedRepetition && completedRepetition.isAccepted) {
      activeCueEn = 'Repetition accepted! Keep the motion smooth.';
      activeCueUr = 'تکرار قبول ہو گئی! حرکت ہموار رکھیں۔';
    } else if (circStep.sweepDeg >= 250) {
      activeCueEn = `Complete the circle and return to start (${Math.round(circStep.sweepDeg)}° / 360°).`;
      activeCueUr = `دائرہ مکمل کر کے ابتدائی پوزیشن پر واپس آئیں (${Math.round(circStep.sweepDeg)}° / 360°)۔`;
    } else if (nextPhase !== 'REST') {
      activeCueEn = `Continue the circle (${Math.round(circStep.sweepDeg)}° / 360°).`;
      activeCueUr = `دائرہ جاری رکھیں (${Math.round(circStep.sweepDeg)}° / 360°)۔`;
    }

    const updatedCycleTracker: CyclicRepTracker = {
      ...prevState.cycleTracker,
      lastFrameTimestampMs: frame.timestampMs,
    };

    const circQuadrantsCount =
      ((circStep.tracker.quadrantsMask & 1) ? 1 : 0) +
      ((circStep.tracker.quadrantsMask & 2) ? 1 : 0) +
      ((circStep.tracker.quadrantsMask & 4) ? 1 : 0) +
      ((circStep.tracker.quadrantsMask & 8) ? 1 : 0);

    const circTelemetry: RuleDebugTelemetry = {
      exerciseId: exercise.exercise_id,
      poseAvgConfidence: computeFrameAvgConfidence(frame),
      frameReliable: true,
      qualityGateReady: qualityStatus.isReady,
      qualityGateReason: 'OK',
      startPositionValid: true,
      phase: nextPhase,
      measuredAngleDeg: Math.round(circStep.bearingDeg),
      peakAngleDeg: Math.round(circStep.sweepDeg),
      targetAngleDeg: 360,
      startThresholdDeg: 60,
      peakThresholdDeg: 325,
      restThresholdDeg: 0,
      trunkInclinationDeg: analysis.trunkInclinationDeg ?? null,
      elbowAngleDeg: null,
      movementDirection:
        circStep.tracker.direction === 1
          ? 'CW'
          : circStep.tracker.direction === -1
            ? 'CCW'
            : 'none',
      activeSide: circStep.activeSide,
      accumulatedSweepDeg: Math.round(circStep.sweepDeg),
      elbowSweepDeg: Math.round(circStep.tracker.signedElbowSweepDeg),
      quadrantsVisited: circQuadrantsCount,
      circularityRatio: Number(circStep.circularityRatio.toFixed(2)),
      validatorRejectionReason:
        circStep.rejectionViolation?.code ??
        circStep.activeViolations[0]?.code ??
        'NONE',
      attemptState: nextAttemptState,
      validPeakObserved: circStep.sweepDeg >= 180,
      directionReversals: Math.round(circStep.tracker.oppositeSweepDeg),
      transientPauseFrames: 0,
      completedRepCount: nextRepCount,
      rejectedCount: nextRejectedCount,
      jointCoords: summarizeJointCoords(frame, circStep.activeSide),
    };

    return {
      state: withSyncedExerciseCounts({
        ...prevState,
        phase: nextPhase,
        repCount: nextRepCount,
        rejectedCount: nextRejectedCount,
        attemptState: nextAttemptState,
        currentRepPeakAngleDeg: completedRepetition
          ? 0
          : Math.round(circStep.sweepDeg),
        currentRepViolations: circStep.activeViolations,
        allViolations,
        lastMeasuredAngleDeg: Math.round(circStep.bearingDeg),
        activeCueEn,
        activeCueUr,
        isPausedByQualityGate: false,
        transientPauseFrames: 0,
        activeViolations: circStep.activeViolations,
        activeSide: circStep.activeSide,
        lastCompletedRepTimestampMs: lastRepTs,
        circumductionLastBearingDeg: circStep.bearingDeg,
        circumductionAccumulatedDeg:
          circStep.outcome === 'accepted' || circStep.outcome === 'rejected'
            ? 0
            : circStep.sweepDeg,
        circumductionTracker: circStep.tracker,
        cycleTracker: updatedCycleTracker,
        debugTelemetry: circTelemetry,
      }),
      completedRepetition,
    };
  }

  // =========================================================================
  // CYCLIC EXERCISE-SPECIFIC EVALUATION & VALIDATION
  // =========================================================================
  let measuredExcursionDeg = 0;
  let rawAngleDeg = 0;
  let detectedFrameViolations: MovementRuleViolation[] = [];
  let detectedActiveSide: 'left' | 'right' | 'bilateral' =
    prevState.activeSide || 'left';
  let customPeakRatio: number | null = null;
  let customStartRatio: number | null = null;
  let customMinStartDeg: number | null = null;
  let customMinPeakDeg: number | null = null;
  let exerciseValidation: ExerciseFrameValidation | null = null;
  const isRehab246Exercise = isRehab246AppExercise(exercise.exercise_id);
  let rehab246FramePostureSample: Partial<Rehab246CyclePostureStats> | null = null;

  // Pre-compute exercise-specific FSM thresholds once per exercise (MobiPhysio & REHAB24-6)
  if (exercise.exercise_id === 2) {
    customStartRatio = 0.25;
    customPeakRatio = 0.60;
    customMinStartDeg = 12; // PR #3 MobiPhysio E03 threshold
    customMinPeakDeg = 28;
  } else if (exercise.exercise_id === 5 || exercise.exercise_id === 10) {
    customStartRatio = 0.22;
    customPeakRatio = 0.55;
    customMinStartDeg = 14; // PR #3 MobiPhysio E07/E08 threshold
    customMinPeakDeg = 35;
  } else if (exercise.exercise_id === 6) {
    customStartRatio = 0.25;
    customPeakRatio = 0.65;
    customMinStartDeg = 12;
    customMinPeakDeg = 24;
  } else if (exercise.exercise_id === 7) {
    customStartRatio = 0.22;
    customPeakRatio = 0.65;
    customMinStartDeg = 18;
    customMinPeakDeg = 45;
  } else if (exercise.exercise_id === 9) {
    customStartRatio = 0.22;
    customPeakRatio = 0.62;
    customMinStartDeg = 18;
    customMinPeakDeg = 45;
  }

  const effectiveMinPeakDeg = Math.min(
    customMinPeakDeg ?? 25,
    Math.max(12, Math.round(targetDeg * 0.80)),
  );
  const peakThreshold = Math.min(
    targetDeg,
    Math.max(
      effectiveMinPeakDeg,
      Math.round(targetDeg * (customPeakRatio ?? 0.78)),
    ),
  );
  const effectiveMinStartDeg = Math.min(
    customMinStartDeg ?? (customStartRatio !== null ? 15 : 18),
    Math.max(8, Math.round(targetDeg * 0.35)),
  );
  const startThreshold = Math.min(
    Math.max(8, peakThreshold - 5),
    Math.max(
      effectiveMinStartDeg,
      Math.round(targetDeg * (customStartRatio ?? 0.25)),
    ),
  );
  const restReturnThreshold = Math.min(
    Math.max(6, startThreshold - 3),
    Math.min(22, Math.max(8, Math.round(targetDeg * 0.22))),
  );
  const isActiveCycle = prevState.phase !== 'REST';

  if (exercise.exercise_id === 1) {
    // Shoulder Abduction: verify required upper-body arm landmarks are reliable (hips optional for waist-up framing)
    const j = frame.joints;
    const minConf = 0.35;
    const leftOk =
      !j.left_shoulder.isMissing &&
      !j.left_elbow.isMissing &&
      !j.left_wrist.isMissing &&
      j.left_shoulder.confidence >= minConf &&
      j.left_elbow.confidence >= minConf &&
      j.left_wrist.confidence >= minConf;
    const rightOk =
      !j.right_shoulder.isMissing &&
      !j.right_elbow.isMissing &&
      !j.right_wrist.isMissing &&
      j.right_shoulder.confidence >= minConf &&
      j.right_elbow.confidence >= minConf &&
      j.right_wrist.confidence >= minConf;

    if (!leftOk && !rightOk) {
      return {
        state: buildPausedOrResetState({
          prevState,
          frame,
          exercise,
          qualityStatus,
          reason: 'ABDUCTION_ARM_OCCLUDED',
          cueEn: 'Required joints temporarily occluded — pausing assessment.',
          cueUr: 'اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
          forceReset: false,
        }),
        completedRepetition: null,
      };
    }

    const analysis = evaluateShoulderAbductionFrame(
      frame,
      prevState.currentSet,
      nextAttemptRepNo,
      targetDeg,
      workingSide,
    );
    measuredExcursionDeg = analysis.measuredExcursionDeg;
    detectedActiveSide = analysis.activeSide;
    exerciseValidation = validateShoulderAbductionMovement({
      frame,
      analysis,
      setNo: prevState.currentSet,
      repNo: nextAttemptRepNo,
      restReturnThreshold,
      peakThreshold,
      isActiveCycle,
    });
    detectedFrameViolations = exerciseValidation.violations;
  } else if (exercise.exercise_id === 2) {
    // MobiPhysio E03 — Shoulder External Rotation (validated by local exerciseRepValidator)
    const analysis = analyzeShoulderExternalRotationFrame(frame, {
      protocol: shoulderExternalRotationProtocol,
      workingSide,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return {
        state: buildPausedOrResetState({
          prevState,
          frame,
          exercise,
          qualityStatus,
          reason: `CIRC_UNRELIABLE:${analysis.missingJoints.join(',') || analysis.lowConfidenceJoints.join(',')}`,
          cueEn: 'Required joints temporarily occluded — pausing assessment.',
          cueUr: 'اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
          forceReset: false,
        }),
        completedRepetition: null,
      };
    }
    measuredExcursionDeg = analysis.primaryAngleDeg;
    detectedActiveSide =
      analysis.activeSide === 'axial' ? 'left' : analysis.activeSide;
    exerciseValidation = validateShoulderExternalRotationMovement({
      frame,
      analysis,
      setNo: prevState.currentSet,
      repNo: nextAttemptRepNo,
      startThreshold,
      restReturnThreshold,
      peakThreshold,
      isActiveCycle,
    });
    detectedFrameViolations = exerciseValidation.violations;
  } else if (exercise.exercise_id === 5) {
    // MobiPhysio E07 — Hip Flexion (required supine position; local exerciseRepValidator)
    const analysis = analyzeHipFlexionFrame(frame, {
      protocol: hipFlexionProtocol,
      workingSide,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return {
        state: buildPausedOrResetState({
          prevState,
          frame,
          exercise,
          qualityStatus,
          reason: `CIRC_UNRELIABLE:${analysis.missingJoints.join(',') || analysis.lowConfidenceJoints.join(',')}`,
          cueEn: 'Required joints temporarily occluded — pausing assessment.',
          cueUr: 'اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
          forceReset: false,
        }),
        completedRepetition: null,
      };
    }
    measuredExcursionDeg = analysis.primaryAngleDeg;
    detectedActiveSide =
      analysis.activeSide === 'right' ? 'right' : 'left';
    exerciseValidation = validateHipFlexionMovement({
      frame,
      analysis,
      tracker: prevState.cycleTracker,
      setNo: prevState.currentSet,
      repNo: nextAttemptRepNo,
      restReturnThreshold,
      peakThreshold,
      isActiveCycle,
    });
    detectedFrameViolations = exerciseValidation.violations;
  } else if (exercise.exercise_id === 10) {
    // MobiPhysio E08 — Lumbar Flexion (standing or supine; local exerciseRepValidator)
    const analysis = analyzeLumbarFlexionFrame(frame, {
      protocol: lumbarFlexionProtocol,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return {
        state: buildPausedOrResetState({
          prevState,
          frame,
          exercise,
          qualityStatus,
          reason: `CIRC_UNRELIABLE:${analysis.missingJoints.join(',') || analysis.lowConfidenceJoints.join(',')}`,
          cueEn: 'Required joints temporarily occluded — pausing assessment.',
          cueUr: 'اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
          forceReset: false,
        }),
        completedRepetition: null,
      };
    }
    measuredExcursionDeg = analysis.primaryAngleDeg;
    detectedActiveSide = 'bilateral';
    exerciseValidation = validateLumbarFlexionMovement({
      frame,
      analysis,
      tracker: prevState.cycleTracker,
      setNo: prevState.currentSet,
      repNo: nextAttemptRepNo,
      restReturnThreshold,
      peakThreshold,
      isActiveCycle,
    });
    detectedFrameViolations = exerciseValidation.violations;
  } else if (exercise.exercise_id === 6) {
    // =========================================================================
    // REHAB24-6 Ex4: LEG ABDUCTION (Standing Hip Abduction)
    // Paper: "Sideway raising of the straightened leg" (unilateral leg choice)
    // =========================================================================
    const analysis = analyzeLegAbductionFrame(frame, {
      protocol: legAbductionProtocol,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return {
        state: buildPausedOrResetState({
          prevState,
          frame,
          exercise,
          qualityStatus,
          reason: `LEG_ABD_UNRELIABLE:${analysis.missingJoints.join(',') || analysis.lowConfidenceJoints.join(',')}`,
          cueEn: 'Required leg joints temporarily occluded — pausing assessment.',
          cueUr: 'ٹانگ کے اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
          forceReset: false,
        }),
        completedRepetition: null,
      };
    }

    measuredExcursionDeg = analysis.primaryAngleDeg;
    rawAngleDeg = analysis.primaryAngleDeg;
    detectedActiveSide = analysis.activeSide === 'right' ? 'right' : 'left';

    const liftingKneeDeg = analysis.measurements.knee_flexion_angle_deg ?? 180;
    const trunkLeanDeg = analysis.trunkInclinationDeg ?? 0;
    const pelvicTiltDeg = analysis.measurements.pelvic_tilt_deg ?? 0;
    const activeLegSide = detectedActiveSide;
    rehab246FramePostureSample = {
      maxTrunkLeanDeg: measuredExcursionDeg >= 12 ? trunkLeanDeg : 0,
      maxPelvicTiltDeg: measuredExcursionDeg >= 12 ? pelvicTiltDeg : 0,
      minLiftingKneeDeg: measuredExcursionDeg >= 12 ? liftingKneeDeg : 180,
    };

    // Ex4 Mistake 1: Lifting knee bent instead of straightened leg
    if (measuredExcursionDeg >= 12 && liftingKneeDeg < 155) {
      detectedFrameViolations.push({
        code: 'KNEE_BENT_INWARD',
        title_en:
          activeLegSide === 'right'
            ? 'Right knee bent during abduction'
            : 'Left knee bent during abduction',
        title_ur:
          activeLegSide === 'right'
            ? 'ٹانگ اٹھاتے وقت دایاں گھٹنا مڑا ہوا'
            : 'ٹانگ اٹھاتے وقت بایاں گھٹنا مڑا ہوا',
        cue_en: 'Keep your lifting knee straight as you raise your leg sideways.',
        cue_ur: 'ٹانگ سائیڈ میں اٹھاتے ہوئے اپنا گھٹنا بالکل سیدھا رکھیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: liftingKneeDeg,
        target_angle_deg: 175,
        affectedJoints: [
          `${activeLegSide}_hip`,
          `${activeLegSide}_knee`,
          `${activeLegSide}_ankle`,
        ],
        affectedBones: [
          [`${activeLegSide}_hip`, `${activeLegSide}_knee`],
          [`${activeLegSide}_knee`, `${activeLegSide}_ankle`],
        ],
      });
    }

    // Ex4 Mistake 2: Unwanted lateral torso tilt
    if (measuredExcursionDeg >= 12 && trunkLeanDeg > 14) {
      const dir = String(analysis.compensationIndicators.trunkLeanDirection ?? 'side');
      detectedFrameViolations.push({
        code: 'TRUNK_LEAN',
        title_en: `Trunk leaned ${dir}`,
        title_ur: `دھڑ ${dir === 'right' ? 'دائیں' : 'بائیں'} طرف جھک گیا`,
        cue_en: 'Keep your torso upright; avoid leaning away from the lifting leg.',
        cue_ur: 'دھڑ سیدھا رکھیں؛ ٹانگ اٹھاتے وقت مخالف طرف مت جھکیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: trunkLeanDeg,
        target_angle_deg: 0,
        affectedJoints: ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
        affectedBones: [
          ['left_shoulder', 'right_shoulder'],
          ['left_shoulder', 'left_hip'],
          ['right_shoulder', 'right_hip'],
          ['left_hip', 'right_hip'],
        ],
      });
    }

    // Ex4 Mistake 3: Pelvic tilt / hip hiking
    if (measuredExcursionDeg >= 12 && pelvicTiltDeg > 14) {
      detectedFrameViolations.push({
        code: 'PELVIC_TILT',
        title_en: 'Pelvis tilted during leg lift',
        title_ur: 'ٹانگ اٹھاتے وقت کولہوں کا توازن بگڑ گیا',
        cue_en: 'Keep your pelvis level; do not hike your hip upward.',
        cue_ur: 'کولہوں کو برابر رکھیں؛ کولہے کو اوپر کی طرف مت کھینچیں۔',
        severity: 'Mild',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: pelvicTiltDeg,
        target_angle_deg: 0,
        affectedJoints: ['left_hip', 'right_hip'],
        affectedBones: [['left_hip', 'right_hip']],
      });
    }
  } else if (exercise.exercise_id === 7) {
    // =========================================================================
    // REHAB24-6 Ex6: SQUAT
    // Paper: "Lowering the body by flexing hips and knees while keeping torso upright"
    // =========================================================================
    const analysis = analyzeSquatFrame(frame, {
      protocol: squatProtocol,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return {
        state: buildPausedOrResetState({
          prevState,
          frame,
          exercise,
          qualityStatus,
          reason: `SQUAT_UNRELIABLE:${analysis.missingJoints.join(',') || analysis.lowConfidenceJoints.join(',')}`,
          cueEn: 'Required lower-body joints temporarily occluded — pausing assessment.',
          cueUr: 'نچلے جسم کے اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
          forceReset: false,
        }),
        completedRepetition: null,
      };
    }

    measuredExcursionDeg = analysis.primaryAngleDeg; // squat knee flexion excursion (0° standing -> 90° parallel)
    rawAngleDeg = analysis.measurements.knee_flexion_angle_deg ?? 180;
    detectedActiveSide = 'bilateral';

    const trunkInclinationDeg = analysis.trunkInclinationDeg ?? 0;
    const kneeValgusOffsetNorm = analysis.measurements.knee_valgus_offset_norm ?? 0;
    const kneeAsymDeg = analysis.leftRightAsymmetryDeg ?? 0;
    rehab246FramePostureSample = {
      maxTrunkLeanDeg: measuredExcursionDeg >= 20 ? trunkInclinationDeg : 0,
      maxKneeValgusNorm: measuredExcursionDeg >= 20 ? kneeValgusOffsetNorm : 0,
      maxKneeAsymmetryDeg: measuredExcursionDeg >= 25 ? kneeAsymDeg : 0,
    };

    // Ex6 Mistake 1: Excessive forward torso lean
    if (measuredExcursionDeg >= 20 && trunkInclinationDeg > 35) {
      detectedFrameViolations.push({
        code: 'TRUNK_LEAN',
        title_en: 'Excessive forward trunk lean',
        title_ur: 'دھڑ ضرورت سے زیادہ آگے جھک گیا',
        cue_en: 'Keep your chest upright; avoid leaning too far forward during the squat.',
        cue_ur: 'سینہ اوپر رکھیں؛ اسکواٹ کے دوران زیادہ آگے مت جھکیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: trunkInclinationDeg,
        target_angle_deg: 20,
        affectedJoints: ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
        affectedBones: [
          ['left_shoulder', 'left_hip'],
          ['right_shoulder', 'right_hip'],
          ['left_shoulder', 'right_shoulder'],
        ],
      });
    }

    // Ex6 Mistake 2: Inward knee collapse (medial knee valgus)
    if (measuredExcursionDeg >= 20 && kneeValgusOffsetNorm > 0.22) {
      detectedFrameViolations.push({
        code: 'KNEE_VALGUS',
        title_en: 'Knees caving inward (valgus)',
        title_ur: 'گھٹنے اندر کی طرف جھک رہے ہیں',
        cue_en: 'Keep your knees aligned over your toes; do not let them collapse inward.',
        cue_ur: 'گھٹنوں کو پنجوں کی سیدھ میں رکھیں، اندر کی طرف جھکنے مت دیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: Math.round(kneeValgusOffsetNorm * 100),
        target_angle_deg: 0,
        affectedJoints: [
          'left_hip',
          'left_knee',
          'left_ankle',
          'right_hip',
          'right_knee',
          'right_ankle',
        ],
        affectedBones: [
          ['left_hip', 'left_knee'],
          ['left_knee', 'left_ankle'],
          ['right_hip', 'right_knee'],
          ['right_knee', 'right_ankle'],
        ],
      });
    }

    // Ex6 Mistake 3: Left-right knee flexion asymmetry
    if (measuredExcursionDeg >= 25 && kneeAsymDeg > 20) {
      detectedFrameViolations.push({
        code: 'KNEE_ASYMMETRY',
        title_en: 'Uneven weight shift between legs',
        title_ur: 'دونوں ٹانگوں پر وزن غیر مساوی ہے',
        cue_en: 'Distribute your weight evenly between both legs.',
        cue_ur: 'دونوں ٹانگوں پر وزن برابر رکھیں۔',
        severity: 'Mild',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: kneeAsymDeg,
        target_angle_deg: 0,
        affectedJoints: ['left_knee', 'right_knee', 'left_hip', 'right_hip'],
        affectedBones: [
          ['left_hip', 'left_knee'],
          ['right_hip', 'right_knee'],
        ],
      });
    }
  } else if (exercise.exercise_id === 9) {
    // =========================================================================
    // REHAB24-6 Ex5: FORWARD LUNGE
    // Paper: "Pushing a knee of the back leg down while keeping a right angle (90°) on the front knee"
    // =========================================================================
    const analysis = analyzeForwardLungeFrame(frame, {
      protocol: forwardLungeProtocol,
    });
    if (!analysis.isReliable || analysis.primaryAngleDeg === null) {
      return {
        state: buildPausedOrResetState({
          prevState,
          frame,
          exercise,
          qualityStatus,
          reason: `LUNGE_UNRELIABLE:${analysis.missingJoints.join(',') || analysis.lowConfidenceJoints.join(',')}`,
          cueEn: 'Required lunge joints temporarily occluded — pausing assessment.',
          cueUr: 'لنج کے اہم جوڑ واضح نہیں ہیں — تشخیص عارضی طور پر روک دی گئی ہے۔',
          forceReset: false,
        }),
        completedRepetition: null,
      };
    }

    measuredExcursionDeg = analysis.primaryAngleDeg; // front knee flexion excursion (0° standing -> 90° right angle)
    rawAngleDeg = analysis.measurements.front_knee_angle_deg ?? 180;
    detectedActiveSide = analysis.activeSide === 'right' ? 'right' : 'left';

    const frontSide = detectedActiveSide;
    const trunkInclinationDeg = analysis.trunkInclinationDeg ?? 0;
    const kneeOverToeNorm = analysis.measurements.knee_over_toe_offset_norm ?? 0;
    rehab246FramePostureSample = {
      maxTrunkLeanDeg: measuredExcursionDeg >= 20 ? trunkInclinationDeg : 0,
      maxKneeOverToeNorm: measuredExcursionDeg >= 25 ? kneeOverToeNorm : 0,
    };

    // Ex5 Mistake 1: Excessive forward torso lean
    if (measuredExcursionDeg >= 20 && trunkInclinationDeg > 25) {
      detectedFrameViolations.push({
        code: 'TRUNK_LEAN',
        title_en: 'Excessive forward trunk lean',
        title_ur: 'دھڑ آگے کی طرف زیادہ جھک گیا',
        cue_en: 'Keep your torso tall and upright; avoid pitching forward over your front knee.',
        cue_ur: 'دھڑ سیدھا رکھیں؛ سامنے والے گھٹنے کے اوپر مت جھکیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: trunkInclinationDeg,
        target_angle_deg: 10,
        affectedJoints: ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
        affectedBones: [
          ['left_shoulder', 'left_hip'],
          ['right_shoulder', 'right_hip'],
        ],
      });
    }

    // Ex5 Mistake 2: Front knee pushing excessively past ankle/toes
    if (measuredExcursionDeg >= 25 && kneeOverToeNorm > 0.32) {
      detectedFrameViolations.push({
        code: 'KNEE_PAST_TOES',
        title_en: 'Front knee shifted past toes',
        title_ur: 'سامنے والا گھٹنا پنجوں سے آگے نکل گیا',
        cue_en: 'Keep your front knee stacked at a 90° angle above your ankle.',
        cue_ur: 'سامنے والے گھٹنے کو ٹخنے کے اوپر تقریباً 90 درجے پر رکھیں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: rawAngleDeg,
        target_angle_deg: 90,
        affectedJoints: [
          `${frontSide}_hip`,
          `${frontSide}_knee`,
          `${frontSide}_ankle`,
        ],
        affectedBones: [
          [`${frontSide}_hip`, `${frontSide}_knee`],
          [`${frontSide}_knee`, `${frontSide}_ankle`],
        ],
      });
    }
  } else {
    // Excluded or unknown exercise ID: safely pause without counting repetitions
    return {
      state: withSyncedExerciseCounts(
        resetPendingRepetitionCycle(prevState, {
          isPausedByQualityGate: true,
          activeCueEn: 'This exercise is not supported in the active clinical library.',
          activeCueUr: 'یہ ورزش موجودہ کلینیکل لائبریری میں شامل نہیں ہے۔',
        }),
      ),
      completedRepetition: null,
    };
  }

  // Accumulate distinct violations detected during this ongoing repetition
  const updatedRepViolations = [...prevState.currentRepViolations];
  for (const v of detectedFrameViolations) {
    if (!updatedRepViolations.some(existing => existing.code === v.code)) {
      updatedRepViolations.push(v);
    }
  }

  let nextPhase: MovementPhase = prevState.phase;
  let nextAttemptState = prevState.attemptState || 'IDLE';
  let peakAngle = Math.max(prevState.currentRepPeakAngleDeg, measuredExcursionDeg);
  let completedRepetition: CompletedRepetitionData | null = null;
  let nextRepCount = prevState.repCount;
  let nextRejectedCount = prevState.rejectedCount || 0;
  let allViolations = [...prevState.allViolations];
  let nextLastRepTs = prevState.lastCompletedRepTimestampMs;

  const tracker: CyclicRepTracker = {
    ...prevState.cycleTracker,
    lastFrameTimestampMs: frame.timestampMs,
    lastExcursionDeg: measuredExcursionDeg,
  };

  // Validate starting position whenever at REST
  const isFrameValidStart = exerciseValidation
    ? exerciseValidation.isValidStartPosition
    : measuredExcursionDeg <= restReturnThreshold;

  const isFrameValidPeak = exerciseValidation
    ? exerciseValidation.isValidPeakFrame
    : measuredExcursionDeg >= peakThreshold && detectedFrameViolations.length === 0;

  let nextRehab246PostureStats: Rehab246CyclePostureStats =
    prevState.rehab246PostureStats ?? createInitialRehab246CyclePostureStats();
  if (isRehab246Exercise && rehab246FramePostureSample) {
    if (prevState.phase === 'REST') {
      nextRehab246PostureStats = updateRehab246CyclePostureStats(
        createInitialRehab246CyclePostureStats(),
        rehab246FramePostureSample,
      );
    } else {
      nextRehab246PostureStats = updateRehab246CyclePostureStats(
        nextRehab246PostureStats,
        rehab246FramePostureSample,
      );
    }
  }

  // Guard against side-switching mid-repetition on unilateral exercises (1, 2, 5)
  if (
    isActiveCycle &&
    (exercise.exercise_id === 1 || exercise.exercise_id === 2 || exercise.exercise_id === 5) &&
    tracker.cycleActiveSide &&
    tracker.cycleActiveSide !== 'bilateral' &&
    detectedActiveSide !== 'bilateral' &&
    detectedActiveSide !== tracker.cycleActiveSide &&
    measuredExcursionDeg >= startThreshold
  ) {
    if (!updatedRepViolations.some(v => v.code === 'ACTIVE_SIDE_SWITCHED')) {
      updatedRepViolations.push({
        code: 'ACTIVE_SIDE_SWITCHED',
        title_en: 'Active limb switched mid-repetition',
        title_ur: 'حرکت کے دوران بازو یا ٹانگ بدل گئی',
        cue_en: 'Complete each repetition steadily with the same side.',
        cue_ur: 'ہر حرکت ایک ہی طرف سے مکمل کریں۔',
        severity: 'Needs focus',
        set_no: prevState.currentSet,
        rep_no: nextAttemptRepNo,
        timestamp_ms: frame.timestampMs,
        measured_angle_deg: measuredExcursionDeg,
        target_angle_deg: targetDeg,
        affectedJoints: [],
        affectedBones: [],
      });
    }
  }

  // =========================================================================
  // STRICT FSM REPETITION PHASE & ACCEPTANCE LOGIC
  // =========================================================================
  if (prevState.phase === 'REST') {
    if (isFrameValidStart) {
      tracker.hasValidatedStartPosition = true;
      tracker.startPosture = exerciseValidation?.startPosture ?? null;
      tracker.startTrunkInclinationDeg =
        exerciseValidation?.trunkInclinationDeg ?? null;
      tracker.peakTrunkInclinationDeg =
        exerciseValidation?.trunkInclinationDeg ?? 0;
      tracker.startKneeY = exerciseValidation?.kneeY ?? null;
      tracker.minKneeY = exerciseValidation?.kneeY ?? Infinity;
      tracker.startThighAngleDeg = exerciseValidation?.thighAngleDeg ?? null;
      tracker.peakThighDeltaDeg = 0;
      tracker.concentricMaxDeg = 0;
      tracker.eccentricMinDeg = Infinity;
      tracker.directionReversals = 0;
      tracker.validPeakObserved = false;
      tracker.frameCountInCycle = 0;
      tracker.cycleStartTimestampMs = null;
      tracker.cycleActiveSide = null;
    } else if (
      tracker.hasValidatedStartPosition &&
      measuredExcursionDeg >= startThreshold
    ) {
      // Validated start position was observed; now entering CONCENTRIC phase
      nextPhase = 'CONCENTRIC';
      nextAttemptState = 'IN_PROGRESS';
      peakAngle = measuredExcursionDeg;
      tracker.cycleStartTimestampMs = frame.timestampMs;
      tracker.cycleActiveSide = detectedActiveSide;
      tracker.concentricMaxDeg = measuredExcursionDeg;
      tracker.eccentricMinDeg = Infinity;
      tracker.directionReversals = 0;
      tracker.validPeakObserved = false;
      tracker.frameCountInCycle = 1;
      if (exerciseValidation) {
        tracker.peakTrunkInclinationDeg = Math.max(
          tracker.peakTrunkInclinationDeg,
          exerciseValidation.trunkInclinationDeg,
        );
        if (exerciseValidation.kneeY !== null) {
          tracker.minKneeY = Math.min(tracker.minKneeY, exerciseValidation.kneeY);
        }
        if (
          exerciseValidation.thighAngleDeg !== null &&
          tracker.startThighAngleDeg !== null
        ) {
          tracker.peakThighDeltaDeg = Math.max(
            tracker.peakThighDeltaDeg,
            exerciseValidation.thighAngleDeg - tracker.startThighAngleDeg,
          );
        }
      }
    }
  } else if (prevState.phase === 'CONCENTRIC') {
    tracker.frameCountInCycle += 1;
    if (exerciseValidation) {
      tracker.peakTrunkInclinationDeg = Math.max(
        tracker.peakTrunkInclinationDeg,
        exerciseValidation.trunkInclinationDeg,
      );
      if (exerciseValidation.kneeY !== null) {
        tracker.minKneeY = Math.min(tracker.minKneeY, exerciseValidation.kneeY);
      }
      if (
        exerciseValidation.thighAngleDeg !== null &&
        tracker.startThighAngleDeg !== null
      ) {
        tracker.peakThighDeltaDeg = Math.max(
          tracker.peakThighDeltaDeg,
          exerciseValidation.thighAngleDeg - tracker.startThighAngleDeg,
        );
      }
    }

    // Track erratic back-and-forth dips during concentric ascent
    if (measuredExcursionDeg > tracker.concentricMaxDeg) {
      tracker.concentricMaxDeg = measuredExcursionDeg;
    } else if (
      measuredExcursionDeg > restReturnThreshold &&
      tracker.concentricMaxDeg - measuredExcursionDeg >= 16
    ) {
      tracker.directionReversals += 1;
      tracker.concentricMaxDeg = measuredExcursionDeg;
    }

    if (measuredExcursionDeg >= peakThreshold) {
      nextPhase = 'PEAK';
      if (isFrameValidPeak) {
        tracker.validPeakObserved = true;
      }
    } else if (measuredExcursionDeg <= restReturnThreshold) {
      // Returned to rest without reaching peak threshold (Incomplete ROM)
      if (peakAngle >= startThreshold) {
        const isLowerLimbExercise =
          exercise.exercise_id === 5 ||
          exercise.exercise_id === 6 ||
          exercise.exercise_id === 7 ||
          exercise.exercise_id === 9;
        const incompleteJoints: Array<keyof NormalizedPoseFrame['joints']> =
          isLowerLimbExercise
            ? detectedActiveSide === 'right'
              ? ['right_hip', 'right_knee', 'right_ankle']
              : detectedActiveSide === 'bilateral'
                ? ['left_hip', 'left_knee', 'right_hip', 'right_knee']
                : ['left_hip', 'left_knee', 'left_ankle']
            : detectedActiveSide === 'right'
              ? ['right_shoulder', 'right_elbow', 'right_wrist']
              : ['left_shoulder', 'left_elbow', 'left_wrist'];
        const incompleteBones: Array<
          [keyof NormalizedPoseFrame['joints'], keyof NormalizedPoseFrame['joints']]
        > = isLowerLimbExercise
          ? detectedActiveSide === 'right'
            ? [
                ['right_hip', 'right_knee'],
                ['right_knee', 'right_ankle'],
              ]
            : detectedActiveSide === 'bilateral'
              ? [
                  ['left_hip', 'left_knee'],
                  ['right_hip', 'right_knee'],
                ]
              : [
                  ['left_hip', 'left_knee'],
                  ['left_knee', 'left_ankle'],
                ]
          : detectedActiveSide === 'right'
            ? [
                ['right_shoulder', 'right_elbow'],
                ['right_elbow', 'right_wrist'],
              ]
            : [
                ['left_shoulder', 'left_elbow'],
                ['left_elbow', 'left_wrist'],
              ];

        const incompleteCueEn =
          exercise.exercise_id === 1
            ? 'Raise your arm slightly higher toward shoulder height.'
            : exercise.exercise_id === 2
              ? 'Rotate your forearm slightly further outward while keeping your elbow tucked.'
              : exercise.exercise_id === 5
                ? 'Raise your leg slightly higher toward your target hip flexion angle.'
                : exercise.exercise_id === 10
                  ? 'Draw both knees slightly closer toward your chest within a pain-free range.'
                  : exercise.exercise_id === 6
                    ? 'Raise your straightened leg slightly further out to the side.'
                    : exercise.exercise_id === 7
                      ? 'Lower slightly deeper into the squat if comfortable.'
                      : exercise.exercise_id === 9
                        ? 'Lower your back knee slightly deeper toward a 90° front-knee bend.'
                        : 'Move a little further toward your prescribed target range.';
        const incompleteCueUr =
          exercise.exercise_id === 1
            ? 'اپنا بازو تھوڑا اور اوپر کندھے کی اونچائی تک اٹھائیں۔'
            : exercise.exercise_id === 2
              ? 'کہنی کو پہلو سے لگا کر بازو کو تھوڑا اور باہر گھمائیں۔'
              : exercise.exercise_id === 5
                ? 'ٹانگ کو تھوڑا اور اوپر کولہے کے ہدف زاویے تک اٹھائیں۔'
                : exercise.exercise_id === 10
                  ? 'دونوں گھٹنوں کو بغیر درد کی حد میں تھوڑا اور سینے کے قریب لائیں۔'
                  : exercise.exercise_id === 6
                    ? 'سیدھی ٹانگ کو تھوڑا اور سائیڈ میں اوپر اٹھائیں۔'
                    : exercise.exercise_id === 7
                      ? 'اگر گھٹنوں میں آسانی ہو تو تھوڑا اور نیچے بیٹھیں۔'
                      : exercise.exercise_id === 9
                        ? 'سامنے والے گھٹنے کو 90 درجے کی طرف لاتے ہوئے تھوڑا اور نیچے جھکیں۔'
                        : 'مقررہ ہدف تک تھوڑا اور حرکت کریں۔';

        const incompleteViolation: MovementRuleViolation = {
          code: 'INCOMPLETE_ROM',
          title_en: 'Incomplete range of motion',
          title_ur: 'حرکت کی نامکمل حد',
          cue_en: incompleteCueEn,
          cue_ur: incompleteCueUr,
          severity: 'Needs focus',
          set_no: prevState.currentSet,
          rep_no: nextAttemptRepNo,
          timestamp_ms: frame.timestampMs,
          measured_angle_deg: peakAngle,
          target_angle_deg: targetDeg,
          affectedJoints: incompleteJoints,
          affectedBones: incompleteBones,
        };

        if (!updatedRepViolations.some(v => v.code === 'INCOMPLETE_ROM')) {
          updatedRepViolations.push(incompleteViolation);
        }

        // REJECT THE REPETITION: Do NOT increment repCount!
        nextRejectedCount += 1;
        nextAttemptState = 'COMPLETED_REJECTED';

        completedRepetition = {
          repNo: nextAttemptRepNo,
          setNo: prevState.currentSet,
          peakAngleDeg: peakAngle,
          targetAngleDeg: targetDeg,
          ruleFormScore: Math.max(
            35,
            Math.min(65, Math.round((peakAngle / targetDeg) * 100) - 20),
          ),
          isAccepted: false,
          rejectionReasonEn: updatedRepViolations[0]?.title_en || 'Incomplete range of motion',
          rejectionReasonUr: updatedRepViolations[0]?.title_ur || 'حرکت کی نامکمل حد',
          violations: updatedRepViolations,
        };
        allViolations = [...allViolations, ...updatedRepViolations];
      }
      nextPhase = 'REST';
      peakAngle = 0;
      tracker.hasValidatedStartPosition = isFrameValidStart;
      tracker.validPeakObserved = false;
      tracker.directionReversals = 0;
      tracker.cycleStartTimestampMs = null;
      tracker.cycleActiveSide = null;
      tracker.frameCountInCycle = 0;
    }
  } else if (prevState.phase === 'PEAK') {
    tracker.frameCountInCycle += 1;
    if (exerciseValidation) {
      tracker.peakTrunkInclinationDeg = Math.max(
        tracker.peakTrunkInclinationDeg,
        exerciseValidation.trunkInclinationDeg,
      );
      if (exerciseValidation.kneeY !== null) {
        tracker.minKneeY = Math.min(tracker.minKneeY, exerciseValidation.kneeY);
      }
      if (
        exerciseValidation.thighAngleDeg !== null &&
        tracker.startThighAngleDeg !== null
      ) {
        tracker.peakThighDeltaDeg = Math.max(
          tracker.peakThighDeltaDeg,
          exerciseValidation.thighAngleDeg - tracker.startThighAngleDeg,
        );
      }
    }
    if (isFrameValidPeak) {
      tracker.validPeakObserved = true;
    }
    if (
      measuredExcursionDeg < peakThreshold - 6 ||
      peakAngle - measuredExcursionDeg >= 12
    ) {
      nextPhase = 'ECCENTRIC';
      tracker.eccentricMinDeg = measuredExcursionDeg;
    }
  } else if (prevState.phase === 'ECCENTRIC') {
    tracker.frameCountInCycle += 1;

    // Track erratic upward bounces during eccentric return
    if (measuredExcursionDeg < tracker.eccentricMinDeg) {
      tracker.eccentricMinDeg = measuredExcursionDeg;
    } else if (measuredExcursionDeg - tracker.eccentricMinDeg >= 16) {
      tracker.directionReversals += 1;
      tracker.eccentricMinDeg = measuredExcursionDeg;
    }

    if (measuredExcursionDeg <= restReturnThreshold) {
      const cycleDurationMs =
        tracker.cycleStartTimestampMs !== null
          ? frame.timestampMs - tracker.cycleStartTimestampMs
          : 0;

      // Reject erratic random back-and-forth oscillations (>= 3 reversals ignores 1..2 single-frame 30fps blips)
      if (tracker.directionReversals >= 3) {
        if (!updatedRepViolations.some(v => v.code === 'ERRATIC_MOVEMENT')) {
          updatedRepViolations.push({
            code: 'ERRATIC_MOVEMENT',
            title_en: 'Erratic or unsteady movement pattern',
            title_ur: 'غیر مستحکم یا بے ترتیب حرکت',
            cue_en: 'Move smoothly in one steady lift and controlled return.',
            cue_ur: 'ایک متوازن حرکت میں اوپر جائیں اور آہستہ واپس آئیں۔',
            severity: 'Needs focus',
            set_no: prevState.currentSet,
            rep_no: nextAttemptRepNo,
            timestamp_ms: frame.timestampMs,
            measured_angle_deg: peakAngle,
            target_angle_deg: targetDeg,
            affectedJoints: [],
            affectedBones: [],
          });
        }
      }

      // Reject if peak never satisfied exercise-specific biomechanical requirements
      if (!tracker.validPeakObserved) {
        if (updatedRepViolations.length === 0) {
          updatedRepViolations.push({
            code: 'INVALID_EXERCISE_PATTERN',
            title_en: 'Movement did not match selected exercise',
            title_ur: 'حرکت منتخب ورزش کے مطابق نہیں تھی',
            cue_en: `Follow the exact movement pattern for ${exercise.name}.`,
            cue_ur: 'منتخب ورزش کے درست طریقے کے مطابق حرکت کریں۔',
            severity: 'Needs focus',
            set_no: prevState.currentSet,
            rep_no: nextAttemptRepNo,
            timestamp_ms: frame.timestampMs,
            measured_angle_deg: peakAngle,
            target_angle_deg: targetDeg,
            affectedJoints: [],
            affectedBones: [],
          });
        }
      }

      const isTooFastSpike = cycleDurationMs < MIN_CYCLE_DURATION_MS;

      if (!isWithinRepCooldown && !isTooFastSpike) {
        const hasFormViolations = updatedRepViolations.length > 0;

        if (!hasFormViolations && tracker.validPeakObserved) {
          // ACCEPTED REPETITION! (Non-REHAB24-6 exercises preserved unchanged)
          nextRepCount = Math.min(targetReps, prevState.repCount + 1);
          nextAttemptState = 'COMPLETED_ACCEPTED';
          const romRatio = Math.min(1, peakAngle / Math.max(1, targetDeg));
          const ruleFormScore = Math.max(
            90,
            Math.min(100, Math.round(romRatio * 100)),
          );

          completedRepetition = {
            repNo: nextRepCount,
            setNo: prevState.currentSet,
            peakAngleDeg: peakAngle,
            targetAngleDeg: targetDeg,
            ruleFormScore,
            isAccepted: true,
            violations: [],
          };
          nextLastRepTs = frame.timestampMs;
        } else {
          // REJECTED REPETITION! DO NOT increment accepted repCount!
          nextRejectedCount += 1;
          nextAttemptState = 'COMPLETED_REJECTED';
          const primaryViolation = updatedRepViolations[0];
          const ruleFormScore = Math.max(
            40,
            Math.min(65, 80 - updatedRepViolations.length * 12),
          );

          completedRepetition = {
            repNo: nextAttemptRepNo,
            setNo: prevState.currentSet,
            peakAngleDeg: peakAngle,
            targetAngleDeg: targetDeg,
            ruleFormScore,
            isAccepted: false,
            rejectionReasonEn: primaryViolation?.title_en ?? 'Form violation detected',
            rejectionReasonUr: primaryViolation?.title_ur ?? 'فارم کی غلطی پائی گئی',
            violations: updatedRepViolations,
          };
          allViolations = [...allViolations, ...updatedRepViolations];
          nextLastRepTs = frame.timestampMs;
        }
      }

      // Reset cycle state for next repetition, preserving validated start if resting cleanly
      nextPhase = 'REST';
      peakAngle = 0;
      tracker.hasValidatedStartPosition = isFrameValidStart;
      tracker.validPeakObserved = false;
      tracker.directionReversals = 0;
      tracker.cycleStartTimestampMs = null;
      tracker.cycleActiveSide = null;
      tracker.frameCountInCycle = 0;
      if (isFrameValidStart && exerciseValidation) {
        tracker.startPosture = exerciseValidation.startPosture;
        tracker.startTrunkInclinationDeg = exerciseValidation.trunkInclinationDeg;
        tracker.startKneeY = exerciseValidation.kneeY;
        tracker.startThighAngleDeg = exerciseValidation.thighAngleDeg;
      }
    }
  }

  // =========================================================================
  // ACTIONABLE BILINGUAL AI COACH CUE GENERATION
  // =========================================================================
  let activeCueEn = 'Stand steady — ready when you are.';
  let activeCueUr = 'متوازن رہیں — جب تیار ہوں حرکت شروع کریں۔';

  if (nextRepCount >= targetReps) {
    activeCueEn = 'Target completed! Great job.';
    activeCueUr = 'ہدف مکمل ہو گیا! شاندار کارکردگی۔';
  } else if (detectedFrameViolations.length > 0) {
    activeCueEn = detectedFrameViolations[0].cue_en;
    activeCueUr = detectedFrameViolations[0].cue_ur;
  } else if (completedRepetition && !completedRepetition.isAccepted) {
    const reasonCueEn =
      completedRepetition.violations[0]?.cue_en || 'Please maintain correct form.';
    const reasonCueUr =
      completedRepetition.violations[0]?.cue_ur || 'براہ کرم صحیح فارم برقرار رکھیں۔';
    activeCueEn = `Attempt not counted: ${reasonCueEn}`;
    activeCueUr = `کوشش شمار نہیں ہوئی: ${reasonCueUr}`;
  } else if (completedRepetition && completedRepetition.isAccepted) {
    activeCueEn = 'Great repetition! Form was smooth and controlled.';
    activeCueUr = 'بہترین! حرکت متوازن اور درست تھی۔';
  } else if (nextPhase === 'REST' && !tracker.hasValidatedStartPosition && exerciseValidation?.startGuidanceEn) {
    activeCueEn = exerciseValidation.startGuidanceEn;
    activeCueUr = exerciseValidation.startGuidanceUr ?? activeCueUr;
  } else if (nextPhase === 'CONCENTRIC') {
    if (exercise.exercise_id === 1) {
      activeCueEn = `Raise smoothly toward shoulder height (${measuredExcursionDeg}° / ${targetDeg}°).`;
      activeCueUr = `کندھے کی اونچائی تک آہستہ بازو اٹھائیں (${measuredExcursionDeg}° / ${targetDeg}°)۔`;
    } else if (exercise.exercise_id === 2) {
      activeCueEn = `Rotate forearm smoothly outward, elbow tucked (${measuredExcursionDeg}° / ${targetDeg}°).`;
      activeCueUr = `کہنی پہلو سے لگا کر کلائی باہر گھمائیں (${measuredExcursionDeg}° / ${targetDeg}°)۔`;
    } else if (exercise.exercise_id === 5) {
      activeCueEn = `Lift your leg smoothly toward target hip flexion (${measuredExcursionDeg}° / ${targetDeg}°).`;
      activeCueUr = `ٹانگ کو آہستہ کولہے کے ہدف زاویے تک اٹھائیں (${measuredExcursionDeg}° / ${targetDeg}°)۔`;
    } else if (exercise.exercise_id === 10) {
      activeCueEn = `Draw both knees gently toward your chest (${measuredExcursionDeg}° / ${targetDeg}°).`;
      activeCueUr = `دونوں گھٹنوں کو آہستہ سینے کی طرف لائیں (${measuredExcursionDeg}° / ${targetDeg}°)۔`;
    } else if (exercise.exercise_id === 6) {
      activeCueEn = `Lift your straight leg smoothly out to the side (${measuredExcursionDeg}° / ${targetDeg}°).`;
      activeCueUr = `سیدھی ٹانگ کو آہستہ سائیڈ میں اٹھائیں (${measuredExcursionDeg}° / ${targetDeg}°)۔`;
    } else if (exercise.exercise_id === 7) {
      activeCueEn = `Lower smoothly into your squat (${measuredExcursionDeg}° / ${targetDeg}°).`;
      activeCueUr = `آہستہ سے اسکواٹ میں نیچے بیٹھیں (${measuredExcursionDeg}° / ${targetDeg}°)۔`;
    } else if (exercise.exercise_id === 9) {
      activeCueEn = `Lower your back knee with front knee near 90° (${measuredExcursionDeg}° / ${targetDeg}°).`;
      activeCueUr = `سامنے کا گھٹنا 90 درجے پر رکھتے ہوئے نیچے جائیں (${measuredExcursionDeg}° / ${targetDeg}°)۔`;
    } else {
      activeCueEn = `Move steadily toward your ${targetDeg}° target (${measuredExcursionDeg}°).`;
      activeCueUr = `اپنے ${targetDeg}° ہدف کی طرف حرکت جاری رکھیں (${measuredExcursionDeg}°)۔`;
    }
  } else if (nextPhase === 'PEAK') {
    activeCueEn = 'Target reached — hold briefly and return slowly.';
    activeCueUr = 'ہدف مکمل ہوا — تھوڑا رکیں اور آہستہ واپس آئیں۔';
  } else if (nextPhase === 'ECCENTRIC') {
    if (exercise.exercise_id === 6) {
      activeCueEn = 'Lower your leg slowly back to the starting stance.';
      activeCueUr = 'ٹانگ کو آہستہ سے واپس ابتدائی پوزیشن پر لائیں۔';
    } else if (exercise.exercise_id === 7 || exercise.exercise_id === 9) {
      activeCueEn = 'Push smoothly back up to a balanced upright stance.';
      activeCueUr = 'توازن کے ساتھ آہستہ واپس سیدھے کھڑے ہو جائیں۔';
    } else {
      activeCueEn = 'Control your movement while returning to the starting position.';
      activeCueUr = 'ابتدائی پوزیشن پر واپس آتے وقت حرکت پر قابو رکھیں۔';
    }
  }

  const angleDelta = measuredExcursionDeg - prevState.lastMeasuredAngleDeg;
  const movementDirection: RuleDebugTelemetry['movementDirection'] =
    angleDelta > 1.5 ? 'increasing' : angleDelta < -1.5 ? 'decreasing' : 'steady';

  const sideForElbow = detectedActiveSide === 'right' ? 'right' : 'left';
  const elbowAngleDeg =
    !frame.joints[`${sideForElbow}_shoulder`].isMissing &&
    !frame.joints[`${sideForElbow}_elbow`].isMissing &&
    !frame.joints[`${sideForElbow}_wrist`].isMissing
      ? Math.round(
          calculateJointAngleDeg(
            frame.joints[`${sideForElbow}_shoulder`],
            frame.joints[`${sideForElbow}_elbow`],
            frame.joints[`${sideForElbow}_wrist`],
          ),
        )
      : null;

  const rejectionReason =
    completedRepetition && !completedRepetition.isAccepted
      ? completedRepetition.violations[0]?.code ?? completedRepetition.rejectionReasonEn ?? 'REJECTED'
      : detectedFrameViolations[0]?.code ??
        (nextPhase === 'REST' && !tracker.hasValidatedStartPosition
          ? 'AWAITING_START_POS'
          : 'NONE');

  const cyclicTelemetry: RuleDebugTelemetry = {
    exerciseId: exercise.exercise_id,
    poseAvgConfidence: computeFrameAvgConfidence(frame),
    frameReliable: true,
    qualityGateReady: qualityStatus.isReady,
    qualityGateReason: 'OK',
    startPositionValid: tracker.hasValidatedStartPosition,
    phase: nextPhase,
    measuredAngleDeg: Math.round(measuredExcursionDeg),
    peakAngleDeg: Math.round(completedRepetition ? completedRepetition.peakAngleDeg : peakAngle),
    targetAngleDeg: targetDeg,
    startThresholdDeg: startThreshold,
    peakThresholdDeg: peakThreshold,
    restThresholdDeg: restReturnThreshold,
    trunkInclinationDeg: exerciseValidation?.trunkInclinationDeg ?? null,
    elbowAngleDeg,
    movementDirection,
    activeSide: detectedActiveSide,
    accumulatedSweepDeg: Math.round(measuredExcursionDeg),
    elbowSweepDeg: 0,
    quadrantsVisited: 0,
    circularityRatio: 0,
    validatorRejectionReason: rejectionReason,
    attemptState: nextAttemptState,
    validPeakObserved: tracker.validPeakObserved,
    directionReversals: tracker.directionReversals,
    transientPauseFrames: 0,
    completedRepCount: nextRepCount,
    rejectedCount: nextRejectedCount,
    jointCoords: summarizeJointCoords(frame, detectedActiveSide),
  };

  const nextRehab246LiveFormScore: number | null = isRehab246Exercise
    ? completedRepetition
      ? completedRepetition.ruleFormScore
      : nextPhase !== 'REST'
        ? computeRehab246LiveFormScore({
            exerciseId: exercise.exercise_id,
            postureStats: nextRehab246PostureStats,
            activeViolations: detectedFrameViolations,
            cycleViolations: updatedRepViolations,
            directionReversals: tracker.directionReversals,
          })
        : null
    : null;

  return {
    state: withSyncedExerciseCounts({
      ...prevState,
      phase: nextPhase,
      repCount: nextRepCount,
      rejectedCount: nextRejectedCount,
      attemptState: nextAttemptState,
      currentSet: prevState.currentSet,
      currentRepPeakAngleDeg: completedRepetition ? 0 : peakAngle,
      currentRepViolations: completedRepetition || nextPhase === 'REST' ? [] : updatedRepViolations,
      allViolations,
      lastMeasuredAngleDeg: measuredExcursionDeg,
      activeCueEn,
      activeCueUr,
      isPausedByQualityGate: false,
      transientPauseFrames: 0,
      activeViolations: detectedFrameViolations,
      activeSide: detectedActiveSide,
      lastCompletedRepTimestampMs: nextLastRepTs,
      cycleTracker: tracker,
      rehab246PostureStats:
        completedRepetition || nextPhase === 'REST'
          ? createInitialRehab246CyclePostureStats()
          : nextRehab246PostureStats,
      rehab246LiveFormScore: nextRehab246LiveFormScore,
      debugTelemetry: cyclicTelemetry,
    }),
    completedRepetition,
  };
}
