import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CaptureQualityStatus, DetectedPersonCandidate, ExerciseWithAssignment, LiveSessionState, NormalizedPoseFrame, PoseSourceType, RepetitionMetric, SessionAssessmentReport, SupportedLanguage, TemporalInferenceResult, AnatomicalSide } from '../types';
import { findTappedPersonCandidate } from '../utils/geometry';
import { temporalModelService } from '../services/inference/temporalModelService';
import { getMobiPhysioExerciseByAppId, MOBIPHYSIO_QUALITY_MODEL_CONFIG, MobiPhysioExerciseKey } from '../services/ai/mobiphysioModelConfig';
import { getMobiPhysioV2ExerciseByAppId, MOBIPHYSIO_V2_MODEL_CONFIG, MobiPhysioEaaqItemKey, MobiPhysioPaperExerciseCode } from '../services/ai/mobiphysioV2ModelConfig';
import { mobiphysioV2InferenceService, MobiPhysioV2InferenceService } from '../services/ai/mobiphysioV2InferenceService';
import { getRehab246ExerciseByAppId, REHAB246_MODEL_CONFIG, Rehab246ExerciseKey, Rehab246PaperExerciseCode } from '../services/ai/rehab246ModelConfig';
import { rehab246InferenceService, Rehab246InferenceService } from '../services/ai/rehab246InferenceService';
import { getStage1ExerciseByAppId, STAGE1_MODEL_CONFIG, Stage1ExerciseKey } from '../services/ai/stage1ExerciseModelConfig';
import { stage1ExerciseInferenceService, Stage1ExerciseInferenceService, Stage1StabilityTracker } from '../services/ai/stage1ExerciseInferenceService';
import { PoseSequenceBuffer } from '../services/ai/poseSequenceBuffer';
import { rehabiqOnnxService, RehabIQQualityOnnxService } from '../services/ai/rehabiqOnnxService';
import { ExerciseProtocol } from '../data/exerciseProtocols';
import { exerciseProtocolService } from '../services/protocols/protocolService';
import { analyzeSupportedExerciseFrame, MovementAnalysisResult } from '../services/exerciseAnalysis';
import { DiscomfortSafetyGuidance, GuidanceEngine, GuidanceEvaluationResult } from '../services/exerciseAnalysis/guidanceEngine';
import { liveCoachAdapter, LiveCoachGuidanceAdapter } from '../services/rag/liveCoachAdapter';
import { interpolateShortPoseGaps, normalizeToCommon17Joints } from '../services/pose/poseNormalizer';
import { evaluateCaptureQualityGate } from '../services/pose/qualityGate';
import { createInitialRuleEngineState, processFrameWithRuleEngine, RuleEngineState, resetPendingRepetitionCycle } from '../services/pose/ruleEngine';
import { PatientFocusStatus, PersonTracker, TrackedPerson } from '../services/pose/personTracker';
import { azureSpeechService } from '../services/speech/azureSpeechService';
import { applyRehab246EvaluationUpdate, createInitialRehab246StabilitySnapshot, REHAB246_DEFAULT_TRACKING_GRACE_FRAMES, Rehab246StabilitySnapshot } from '../services/ai/rehab246Evaluation';
import { apiClient } from '../services/api/apiClient';
import { CAPTURE_QUALITY_CONSTANTS } from '../constants/pose';
import { createWorkingSideLock, getExerciseLateralityPolicy, resolveAuthoritativeSessionLaterality, WorkingSideLock } from '../services/pose/laterality';
import { advanceBilateralTransition, BilateralWorkflowState, createInitialBilateralWorkflowState, pauseBilateralWorkflow, recordAcceptedBilateralRepetition, resumeBilateralWorkflow } from '../services/pose/bilateralWorkflow';

export type LiveOnnxQualityStatus =
  | 'unsupported'
  | 'initializing'
  | 'buffering'
  | 'ready'
  | 'error';

export interface LiveOnnxQualityState {
  status: LiveOnnxQualityStatus;
  isSupportedExercise: boolean;
  onnxExerciseId: 0 | 1 | 2 | 3 | 4 | null;
  bufferedFrames: number;
  requiredFrames: number;
  /** Raw un-clamped float32 score from predicted_quality_score (preserved for logging/evaluation). */
  rawPredictedScore: number | null;
  /** True while an asynchronous ONNX inference call is in flight; last valid score stays visible. */
  isInferring: boolean;
  lastLatencyMs: number | null;
  lastUpdatedAtMs: number | null;
  errorMessage: string | null;
  modelName: string;
}

export type LiveRehab246Status =
  | 'unsupported'
  | 'buffering'
  | 'ready'
  | 'error';

export interface LiveRehab246State {
  status: LiveRehab246Status;
  isSupportedExercise: boolean;
  exerciseKey: Rehab246ExerciseKey | null;
  paperExerciseCode: Rehab246PaperExerciseCode | null;
  paperExerciseName: string | null;
  bufferedFrames: number;
  minRequiredFrames: number;
  correctnessProbability: number | null;
  correctnessPercent: number | null;
  prediction: 'correct' | 'incorrect' | null;
  /** Synchronized monotonic evaluation sequence ID (prevents stale overwrites). */
  evaluationSeq: number;
  /** Repetition attempt index whose evaluation is currently locked (null before first rep). */
  evaluatedRepIndex: number | null;
  /** True once a repetition has been evaluated and locked against retrospective changes. */
  isRepResultLocked: boolean;
  source: 'rep_locked' | 'live_preview' | null;
  evaluatedFrameStartMs: number | null;
  evaluatedFrameEndMs: number | null;
  /** Smooth real-time biomechanical form score during active movement (null at REST). */
  liveFormScore: number | null;
  /** Immutable locked form score from the latest completed repetition. */
  lockedFormScore: number | null;
  /** Unified UI form score: live score during active movement, locked rep score at rest. */
  displayedFormScore: number | null;
  /** Whether the latest completed repetition passed >= 90% acceptance. */
  lastAccepted: boolean | null;
  /** Exact rejection reason from the latest rejected attempt (null when accepted). */
  lastRejectionReason: string | null;
  lastLatencyMs: number | null;
  lastUpdatedAtMs: number | null;
  errorMessage: string | null;
  modelName: string;
  modelVersion: string;
}

export type LiveMobiPhysioV2Status =
  | 'unsupported'
  | 'buffering'
  | 'ready'
  | 'error';

export interface LiveMobiPhysioV2State {
  status: LiveMobiPhysioV2Status;
  isSupportedExercise: boolean;
  exerciseKey: MobiPhysioExerciseKey | null;
  paperExerciseCode: MobiPhysioPaperExerciseCode | null;
  paperExerciseName: string | null;
  bufferedFrames: number;
  minRequiredFrames: number;
  /** Unified Correct / Incorrect form classification matching REHAB24-6 */
  prediction: 'correct' | 'incorrect' | null;
  correctnessProbability: number | null;
  correctnessPercent: number | null;
  classificationCutoffEaaq: number | null;
  /** Companion MobiPhysio EAAQ 0-100 continuous score + 7-item breakdown */
  predictedEaaqScore: number | null;
  eaaqSubscores: Record<MobiPhysioEaaqItemKey, number> | null;
  primaryFactorsAvgPct: number | null;
  controlFactorsAvgPct: number | null;
  lastLatencyMs: number | null;
  lastUpdatedAtMs: number | null;
  errorMessage: string | null;
  modelName: string;
  modelVersion: string;
}

export type LiveStage1GuardStatus =
  | 'unsupported'
  | 'buffering'
  | 'scanning'
  | 'verified'
  | 'mismatch'
  | 'error';

export interface LiveStage1GuardState {
  status: LiveStage1GuardStatus;
  isSupportedExercise: boolean;
  bufferedFrames: number;
  minRequiredFrames: number;
  detectedExerciseKey: Stage1ExerciseKey | null;
  detectedAppExerciseId: number | null;
  detectedDisplayNameEn: string | null;
  detectedDisplayNameUr: string | null;
  confidence: number | null;
  consecutiveMatches: number;
  requiredConsecutive: number;
  isMismatchActive: boolean;
  lastLatencyMs: number | null;
  lastUpdatedAtMs: number | null;
  errorMessage: string | null;
  modelName: string;
  modelVersion: string;
}

export interface UsePoseTrackingOptions {
  exercise: ExerciseWithAssignment;
  poseSource: PoseSourceType;
  language: SupportedLanguage;
  sessionId: string;
  initialLockedPersonId?: string | null;
  /** Optional ONNX service instance (defaults to app-lifecycle singleton rehabiqOnnxService). */
  onnxService?: RehabIQQualityOnnxService;
  /** Optional MobiPhysio v2 inference service instance (defaults to singleton mobiphysioV2InferenceService). */
  mobiphysioV2Service?: MobiPhysioV2InferenceService;
  /** Optional REHAB24-6 inference service instance (defaults to singleton rehab246InferenceService). */
  rehab246Service?: Rehab246InferenceService;
  /** Optional Stage 1 Exercise Recognition service instance (defaults to singleton stage1ExerciseInferenceService). */
  stage1Service?: Stage1ExerciseInferenceService;
  /** Minimum interval between live ONNX/REHAB24-6 inference calls in milliseconds (default: 2000ms). */
  onnxInferenceIntervalMs?: number;
  /** Optional protocol override (e.g. therapist-approved protocol version). */
  protocolOverride?: ExerciseProtocol | null;
  /** Optional live coach speech adapter override. */
  coachAdapter?: LiveCoachGuidanceAdapter;
  /** Optional grace frame tolerance for temporary tracking loss in REHAB24-6 exercises. */
  rehab246GraceFrames?: number;
  selectedWorkingSide?: AnatomicalSide | null;
  /** Optional explicit 3-way user selection ('left' | 'right' | 'both') for sequential bilateral mode. */
  selectedSideOption?: 'left' | 'right' | 'both' | null;
  workingSideConfirmed?: boolean;
}

function createInitialRehab246State(appExerciseId: number): LiveRehab246State {
  const mapping = getRehab246ExerciseByAppId(appExerciseId);
  if (!mapping) {
    return {
      status: 'unsupported',
      isSupportedExercise: false,
      exerciseKey: null,
      paperExerciseCode: null,
      paperExerciseName: null,
      bufferedFrames: 0,
      minRequiredFrames: REHAB246_MODEL_CONFIG.MIN_VALID_FRAMES_FOR_INFERENCE,
      correctnessProbability: null,
      correctnessPercent: null,
      prediction: null,
      evaluationSeq: 0,
      evaluatedRepIndex: null,
      isRepResultLocked: false,
      source: null,
      evaluatedFrameStartMs: null,
      evaluatedFrameEndMs: null,
      liveFormScore: null,
      lockedFormScore: null,
      displayedFormScore: null,
      lastAccepted: null,
      lastRejectionReason: null,
      lastLatencyMs: null,
      lastUpdatedAtMs: null,
      errorMessage: null,
      modelName: REHAB246_MODEL_CONFIG.MODEL_NAME,
      modelVersion: REHAB246_MODEL_CONFIG.MODEL_VERSION,
    };
  }

  return {
    status: 'buffering',
    isSupportedExercise: true,
    exerciseKey: mapping.exerciseKey,
    paperExerciseCode: mapping.paperAnnotation.paperExerciseCode,
    paperExerciseName: mapping.paperAnnotation.paperExerciseName,
    bufferedFrames: 0,
    minRequiredFrames: REHAB246_MODEL_CONFIG.MIN_VALID_FRAMES_FOR_INFERENCE,
    correctnessProbability: null,
    correctnessPercent: null,
    prediction: null,
    evaluationSeq: 0,
    evaluatedRepIndex: null,
    isRepResultLocked: false,
    source: null,
    evaluatedFrameStartMs: null,
    evaluatedFrameEndMs: null,
    liveFormScore: null,
    lockedFormScore: null,
    displayedFormScore: null,
    lastAccepted: null,
    lastRejectionReason: null,
    lastLatencyMs: null,
    lastUpdatedAtMs: null,
    errorMessage: null,
    modelName: REHAB246_MODEL_CONFIG.MODEL_NAME,
    modelVersion: REHAB246_MODEL_CONFIG.MODEL_VERSION,
  };
}

function createInitialMobiPhysioV2State(
  appExerciseId: number,
): LiveMobiPhysioV2State {
  const mapping = getMobiPhysioV2ExerciseByAppId(appExerciseId);
  if (!mapping) {
    return {
      status: 'unsupported',
      isSupportedExercise: false,
      exerciseKey: null,
      paperExerciseCode: null,
      paperExerciseName: null,
      bufferedFrames: 0,
      minRequiredFrames:
        MOBIPHYSIO_V2_MODEL_CONFIG.MIN_VALID_FRAMES_FOR_INFERENCE,
      prediction: null,
      correctnessProbability: null,
      correctnessPercent: null,
      classificationCutoffEaaq: null,
      predictedEaaqScore: null,
      eaaqSubscores: null,
      primaryFactorsAvgPct: null,
      controlFactorsAvgPct: null,
      lastLatencyMs: null,
      lastUpdatedAtMs: null,
      errorMessage: null,
      modelName: MOBIPHYSIO_V2_MODEL_CONFIG.MODEL_NAME,
      modelVersion: MOBIPHYSIO_V2_MODEL_CONFIG.MODEL_VERSION,
    };
  }

  return {
    status: 'buffering',
    isSupportedExercise: true,
    exerciseKey: mapping.exerciseKey,
    paperExerciseCode: mapping.paperExerciseCode,
    paperExerciseName: mapping.paperAnnotation.paperExerciseName,
    bufferedFrames: 0,
    minRequiredFrames:
      MOBIPHYSIO_V2_MODEL_CONFIG.MIN_VALID_FRAMES_FOR_INFERENCE,
    prediction: null,
    correctnessProbability: null,
    correctnessPercent: null,
    classificationCutoffEaaq: mapping.classificationCutoffEaaq,
    predictedEaaqScore: null,
    eaaqSubscores: null,
    primaryFactorsAvgPct: null,
    controlFactorsAvgPct: null,
    lastLatencyMs: null,
    lastUpdatedAtMs: null,
    errorMessage: null,
    modelName: MOBIPHYSIO_V2_MODEL_CONFIG.MODEL_NAME,
    modelVersion: MOBIPHYSIO_V2_MODEL_CONFIG.MODEL_VERSION,
  };
}

function createInitialOnnxQualityState(
  appExerciseId: number,
  isAlreadyInitialized: boolean,
): LiveOnnxQualityState {
  const mapping = getMobiPhysioExerciseByAppId(appExerciseId);
  if (!mapping) {
    return {
      status: 'unsupported',
      isSupportedExercise: false,
      onnxExerciseId: null,
      bufferedFrames: 0,
      requiredFrames: MOBIPHYSIO_QUALITY_MODEL_CONFIG.SEQUENCE_LENGTH,
      rawPredictedScore: null,
      isInferring: false,
      lastLatencyMs: null,
      lastUpdatedAtMs: null,
      errorMessage: null,
      modelName: MOBIPHYSIO_QUALITY_MODEL_CONFIG.MODEL_NAME,
    };
  }

  return {
    status: isAlreadyInitialized ? 'buffering' : 'initializing',
    isSupportedExercise: true,
    onnxExerciseId: mapping.onnxExerciseId,
    bufferedFrames: 0,
    requiredFrames: MOBIPHYSIO_QUALITY_MODEL_CONFIG.SEQUENCE_LENGTH,
    rawPredictedScore: null,
    isInferring: false,
    lastLatencyMs: null,
    lastUpdatedAtMs: null,
    errorMessage: null,
    modelName: MOBIPHYSIO_QUALITY_MODEL_CONFIG.MODEL_NAME,
  };
}

function createInitialStage1GuardState(
  appExerciseId: number,
): LiveStage1GuardState {
  const mapping = getStage1ExerciseByAppId(appExerciseId);
  return {
    status: mapping ? 'buffering' : 'unsupported',
    isSupportedExercise: mapping !== null,
    bufferedFrames: 0,
    minRequiredFrames: STAGE1_MODEL_CONFIG.MIN_LIVE_FRAMES,
    detectedExerciseKey: null,
    detectedAppExerciseId: null,
    detectedDisplayNameEn: null,
    detectedDisplayNameUr: null,
    confidence: null,
    consecutiveMatches: 0,
    requiredConsecutive: STAGE1_MODEL_CONFIG.MIN_CONSECUTIVE_WINDOWS,
    isMismatchActive: false,
    lastLatencyMs: null,
    lastUpdatedAtMs: null,
    errorMessage: null,
    modelName: STAGE1_MODEL_CONFIG.MODEL_NAME,
    modelVersion: STAGE1_MODEL_CONFIG.MODEL_VERSION,
  };
}

export function usePoseTracking({
  exercise,
  poseSource,
  language,
  sessionId,
  initialLockedPersonId,
  onnxService = rehabiqOnnxService,
  mobiphysioV2Service = mobiphysioV2InferenceService,
  rehab246Service = rehab246InferenceService,
  stage1Service = stage1ExerciseInferenceService,
  onnxInferenceIntervalMs = 2000,
  protocolOverride,
  coachAdapter = liveCoachAdapter,
  rehab246GraceFrames,
  selectedWorkingSide = null,
  selectedSideOption = null,
  workingSideConfirmed = false,
}: UsePoseTrackingOptions) {
  const latestAssignedTargetRangeDeg =
    exercise.assignment?.target_range ?? exercise.default_target_range;
  const [activeTargetRangeDeg, setActiveTargetRangeDeg] = useState<number>(
    latestAssignedTargetRangeDeg,
  );
  const activeTargetRangeDegRef = useRef<number>(latestAssignedTargetRangeDeg);
  const [pendingTargetRangeDeg, setPendingTargetRangeDeg] = useState<
    number | null
  >(null);
  const targetRangeDeg = activeTargetRangeDeg;
  const totalSetsPrescribed =
    exercise.assignment?.prescribed_sets ?? exercise.default_sets ?? 3;
  const prescribedRepsForSession =
    exercise.assignment?.prescribed_reps ?? exercise.default_reps ?? 12;
  const lateralityPolicy = getExerciseLateralityPolicy(exercise.exercise_id);

  // Freeze therapist-assigned laterality once a valid laterality is resolved so
  // active sessions never mutate laterality mid-session; however, if the screen
  // mounted before an in-flight assignment sync finished (!isValid), adopt the
  // fresh valid therapist assignment immediately.
  const lockedSessionLateralityRef = useRef(
    resolveAuthoritativeSessionLaterality(
      exercise.exercise_id,
      exercise.assignment?.laterality,
    ),
  );
  if (
    !lockedSessionLateralityRef.current.isValid ||
    lockedSessionLateralityRef.current.exerciseId !== exercise.exercise_id
  ) {
    const candidateLaterality = resolveAuthoritativeSessionLaterality(
      exercise.exercise_id,
      exercise.assignment?.laterality,
    );
    if (
      candidateLaterality.isValid ||
      lockedSessionLateralityRef.current.exerciseId !== exercise.exercise_id
    ) {
      lockedSessionLateralityRef.current = candidateLaterality;
    }
  }
  const lockedSessionLaterality = lockedSessionLateralityRef.current;
  const effectiveConfirmed =
    lockedSessionLaterality.isValid || Boolean(workingSideConfirmed);
  const authoritativePrescribedLaterality =
    lockedSessionLaterality.normalizedLaterality ??
    exercise.assignment?.laterality ??
    null;
  const authoritativeInitialOption: 'left' | 'right' | 'both' | 'bilateral' | null =
    lockedSessionLaterality.isValid
      ? lockedSessionLaterality.mode === 'SEQUENTIAL_BILATERAL'
        ? 'both'
        : lockedSessionLaterality.mode === 'LEFT_ONLY'
          ? 'left'
          : lockedSessionLaterality.mode === 'RIGHT_ONLY'
            ? 'right'
            : 'bilateral'
      : (selectedSideOption ?? selectedWorkingSide);

  const [bilateralWorkflow, setBilateralWorkflow] =
    useState<BilateralWorkflowState>(() =>
      createInitialBilateralWorkflowState({
        exerciseId: exercise.exercise_id,
        prescribedLaterality: authoritativePrescribedLaterality,
        selectedOption: authoritativeInitialOption,
        totalSets: totalSetsPrescribed,
        prescribedReps: prescribedRepsForSession,
      }),
    );
  const bilateralWorkflowRef = useRef<BilateralWorkflowState>(bilateralWorkflow);
  const hasInitializedWorkflowForConfirmRef = useRef<boolean>(false);

  useEffect(() => {
    if (effectiveConfirmed && !hasInitializedWorkflowForConfirmRef.current) {
      hasInitializedWorkflowForConfirmRef.current = true;
      const initialWf = createInitialBilateralWorkflowState({
        exerciseId: exercise.exercise_id,
        prescribedLaterality: authoritativePrescribedLaterality,
        selectedOption: authoritativeInitialOption,
        totalSets: totalSetsPrescribed,
        prescribedReps: prescribedRepsForSession,
      });
      bilateralWorkflowRef.current = initialWf;
      setBilateralWorkflow(initialWf);
      if (initialWf.mode === 'SEQUENTIAL_BILATERAL' && initialWf.lastAnnouncement) {
        void azureSpeechService.speakCue(
          initialWf.lastAnnouncement.textEn,
          initialWf.lastAnnouncement.textUr,
          language,
          Date.now(),
          true,
        );
      }
    }
  }, [
    effectiveConfirmed,
    exercise.exercise_id,
    authoritativePrescribedLaterality,
    authoritativeInitialOption,
    totalSetsPrescribed,
    prescribedRepsForSession,
    language,
  ]);

  const workingSideLockRef = useRef<WorkingSideLock | null>(null);
  const effectiveSelectedSideForLock: AnatomicalSide | null =
    bilateralWorkflowRef.current.mode === 'SEQUENTIAL_BILATERAL'
      ? (bilateralWorkflowRef.current.activeSide === 'right' ? 'right' : 'left')
      : (lockedSessionLaterality.initialWorkingSide ?? selectedWorkingSide);
  if (effectiveConfirmed) {
    const desiredSide =
      bilateralWorkflowRef.current.mode === 'SEQUENTIAL_BILATERAL'
        ? bilateralWorkflowRef.current.activeSide
        : effectiveSelectedSideForLock;
    if (
      !workingSideLockRef.current ||
      (bilateralWorkflowRef.current.mode === 'SEQUENTIAL_BILATERAL' &&
        workingSideLockRef.current.lockedWorkingSide !== desiredSide)
    ) {
      workingSideLockRef.current = createWorkingSideLock({
        exerciseId: exercise.exercise_id,
        prescribedLaterality: authoritativePrescribedLaterality,
        selectedWorkingSide: desiredSide,
      });
    }
  }
  const lockedWorkingSide = workingSideLockRef.current?.lockedWorkingSide ?? null;

  const [currentFrame, setCurrentFrame] = useState<NormalizedPoseFrame | null>(
    null,
  );
  const [qualityStatus, setQualityStatus] = useState<CaptureQualityStatus>(() =>
    evaluateCaptureQualityGate(null, exercise, {
      brightness: 0.72,
      sharpness: 0.8,
      detectedPeopleCount: 1,
      patientSelected: true,
      selectedPersonId: initialLockedPersonId ?? null,
      consecutiveMissingRequiredFrames: 0,
    }),
  );
  const [ruleState, setRuleState] = useState<RuleEngineState>(() =>
    createInitialRuleEngineState(1, exercise.exercise_id),
  );
  const [repetitionMetrics, setRepetitionMetrics] = useState<
    RepetitionMetric[]
  >([]);
  const repetitionMetricsRef = useRef<RepetitionMetric[]>([]);
  const appendRepetitionMetric = useCallback((metric: RepetitionMetric) => {
    repetitionMetricsRef.current = [...repetitionMetricsRef.current, metric];
    setRepetitionMetrics(repetitionMetricsRef.current);
  }, []);
  const [lastTemporalResult, setLastTemporalResult] =
    useState<TemporalInferenceResult | null>(null);
  const [lockedPersonId, setLockedPersonId] = useState<string | null>(
    initialLockedPersonId ?? null,
  );
  const [trackedPeople, setTrackedPeople] = useState<TrackedPerson[]>([]);
  const [focusStatus, setFocusStatus] = useState<PatientFocusStatus>(
    initialLockedPersonId ? 'explicit_locked' : 'unlocked',
  );
  const activeProtocol = useMemo<ExerciseProtocol | null>(
    () =>
      protocolOverride !== undefined
        ? protocolOverride
        : exerciseProtocolService.getProtocolForExercise(exercise.exercise_id),
    [exercise.exercise_id, protocolOverride],
  );

  const [isPausedByUser, setIsPausedByUserState] = useState<boolean>(false);
  const [sessionState, setSessionState] = useState<LiveSessionState>('ready');
  const [latestAnalysis, setLatestAnalysis] =
    useState<MovementAnalysisResult | null>(null);
  const [latestGuidance, setLatestGuidance] =
    useState<GuidanceEvaluationResult | null>(null);
  const [discomfortBanner, setDiscomfortBanner] =
    useState<DiscomfortSafetyGuidance | null>(null);
  const [onnxQualityState, setOnnxQualityState] = useState<LiveOnnxQualityState>(
    () =>
      createInitialOnnxQualityState(
        exercise.exercise_id,
        onnxService.isInitialized(),
      ),
  );
  const [rehab246State, setRehab246State] = useState<LiveRehab246State>(() =>
    createInitialRehab246State(exercise.exercise_id),
  );
  const [mobiphysioV2State, setMobiphysioV2State] =
    useState<LiveMobiPhysioV2State>(() =>
      createInitialMobiPhysioV2State(exercise.exercise_id),
    );
  const [stage1GuardState, setStage1GuardState] =
    useState<LiveStage1GuardState>(() =>
      createInitialStage1GuardState(exercise.exercise_id),
    );

  const trackerRef = useRef<PersonTracker>(new PersonTracker(45));
  const stage1BufferRef = useRef<NormalizedPoseFrame[]>([]);
  const stage1TrackerRef = useRef<Stage1StabilityTracker>(
    new Stage1StabilityTracker(STAGE1_MODEL_CONFIG.MIN_CONSECUTIVE_WINDOWS),
  );
  const stage1MismatchActiveRef = useRef<boolean>(false);
  const lastStage1InferenceMsRef = useRef<number>(0);
  const sequenceBufferRef = useRef<NormalizedPoseFrame[]>([]);
  const activeRepFramesRef = useRef<NormalizedPoseFrame[]>([]);
  const onnxSequenceBufferRef = useRef<PoseSequenceBuffer>(
    new PoseSequenceBuffer(),
  );
  const mobiphysioV2BufferRef = useRef<NormalizedPoseFrame[]>([]);
  const lastMobiphysioV2InferenceMsRef = useRef<number>(0);
  const lastMobiphysioV2FrameTsRef = useRef<number>(0);
  const mobiphysioV2EvalSeqRef = useRef<number>(0);
  const mobiphysioV2PredictionsHistoryRef = useRef<
    Array<{
      probability: number;
      prediction: 'correct' | 'incorrect';
      eaaq_score: number;
      primary_factors_avg_pct: number | null;
      control_factors_avg_pct: number | null;
      eaaq_subscores: Record<MobiPhysioEaaqItemKey, number> | null;
      valid_frames: number;
      latency_ms: number | null;
      timestamp_ms: number;
    }>
  >([]);
  const rehab246BufferRef = useRef<NormalizedPoseFrame[]>([]);
  const rehab246BaselineFramesRef = useRef<NormalizedPoseFrame[]>([]);
  const rehab246RepFramesRef = useRef<NormalizedPoseFrame[]>([]);
  const rehab246GenerationRef = useRef<number>(0);
  const rehab246EvalSeqRef = useRef<number>(0);
  const rehab246AttemptSeqRef = useRef<number>(0);
  const recordedAttemptIdsRef = useRef<Set<number>>(new Set());
  const rehab246StabilityRef = useRef<Rehab246StabilitySnapshot>(
    createInitialRehab246StabilitySnapshot(0),
  );
  const lastRehab246InferenceMsRef = useRef<number>(0);
  const rehab246PredictionsHistoryRef = useRef<
    Array<{
      probability: number;
      prediction: 'correct' | 'incorrect';
      valid_frames: number;
      latency_ms: number | null;
      timestamp_ms: number;
    }>
  >([]);
  const guidanceEngineRef = useRef<GuidanceEngine>(new GuidanceEngine());
  const previousAnalysisRef = useRef<MovementAnalysisResult | null>(null);
  const sessionStartedMsRef = useRef<number>(Date.now());
  const pauseCountRef = useRef<number>(0);
  const discomfortReportsRef = useRef<Array<{ timestamp_ms: number; note?: string }>>([]);
  const onnxPredictionsHistoryRef = useRef<
    Array<{ score: number; latency_ms: number | null; timestamp_ms: number }>
  >([]);
  const trackingStatsRef = useRef<{
    totalFrames: number;
    reliableFrames: number;
    insufficientTrackingFrames: number;
    confidenceSum: number;
  }>({
    totalFrames: 0,
    reliableFrames: 0,
    insufficientTrackingFrames: 0,
    confidenceSum: 0,
  });
  const onnxGenerationRef = useRef<number>(0);
  const onnxInFlightRef = useRef<boolean>(false);
  const lastOnnxInferenceMsRef = useRef<number>(0);
  const lastReportedBufferCountRef = useRef<number>(0);
  const consecutiveMissingRef = useRef<number>(0);
  const frameCounterRef = useRef<number>(0);
  const lastTelemetryPostMsRef = useRef<number>(0);
  const ruleStateRef = useRef<RuleEngineState>(
    createInitialRuleEngineState(1, exercise.exercise_id),
  );

  const setIsPausedByUser = useCallback(
    (next: boolean | ((prev: boolean) => boolean)) => {
      setIsPausedByUserState(prev => {
        const resolved = typeof next === 'function' ? next(prev) : next;
        if (resolved && !prev) {
          pauseCountRef.current += 1;
          setSessionState('paused');
          coachAdapter.stop();
          const pausedWf = pauseBilateralWorkflow(
            bilateralWorkflowRef.current,
            'USER_PAUSE',
          );
          bilateralWorkflowRef.current = pausedWf;
          setBilateralWorkflow(pausedWf);
        } else if (!resolved && prev) {
          const resumedWf = resumeBilateralWorkflow(bilateralWorkflowRef.current);
          bilateralWorkflowRef.current = resumedWf;
          setBilateralWorkflow(resumedWf);
          setDiscomfortBanner(null);
          setSessionState('tracking');
        }
        return resolved;
      });
    },
    [coachAdapter],
  );

  const reportDiscomfort = useCallback(
    (note?: string) => {
      const nowMs = Date.now();
      discomfortReportsRef.current.push({
        timestamp_ms: nowMs,
        ...(note ? { note } : {}),
      });
      const safetyCue = guidanceEngineRef.current.buildDiscomfortStopGuidance(nowMs);
      setDiscomfortBanner(safetyCue);
      setIsPausedByUser(true);
      void coachAdapter.deliverDiscomfortPauseCue(safetyCue, language);
      return safetyCue;
    },
    [coachAdapter, language, setIsPausedByUser],
  );

  const continueBilateralTransition = useCallback((nowMs: number = Date.now()) => {
    const current = bilateralWorkflowRef.current;
    if (
      current.phase !== 'TRANSITION_TO_RIGHT' &&
      current.phase !== 'SET_COMPLETE_TRANSITION'
    ) {
      return;
    }
    const advanced = advanceBilateralTransition(current, nowMs);
    bilateralWorkflowRef.current = advanced;
    setBilateralWorkflow(advanced);

    // Full clean reset of rule engine, per-rep buffers, attempt dedup set, and
    // per-side REHAB24-6 / MobiPhysio evaluation state so the new anatomical side
    // never inherits stale left-side landmarks, phase, peak angle, cooldown, or
    // attempt IDs (while preserving all completed repetitionMetrics & side scores).
    const freshRule = createInitialRuleEngineState(
      advanced.currentSet,
      exercise.exercise_id,
    );
    ruleStateRef.current = freshRule;
    setRuleState(freshRule);
    sequenceBufferRef.current = [];
    onnxSequenceBufferRef.current.reset();
    activeRepFramesRef.current = [];
    rehab246RepFramesRef.current = [];
    rehab246BaselineFramesRef.current = [];
    mobiphysioV2BufferRef.current = [];
    lastMobiphysioV2InferenceMsRef.current = 0;
    previousAnalysisRef.current = null;
    recordedAttemptIdsRef.current.clear();
    rehab246AttemptSeqRef.current = 0;
    rehab246GenerationRef.current += 1;
    rehab246StabilityRef.current = createInitialRehab246StabilitySnapshot();
    setRehab246State(prev =>
      prev.isSupportedExercise
        ? {
            ...prev,
            bufferedFrames: 0,
            isRepResultLocked: false,
            liveFormScore: null,
            lockedFormScore: null,
            displayedFormScore: null,
            lastAccepted: null,
            lastRejectionReason: null,
            evaluatedRepIndex: null,
          }
        : prev,
    );
    workingSideLockRef.current = createWorkingSideLock({
      exerciseId: exercise.exercise_id,
      prescribedLaterality: exercise.assignment?.laterality,
      selectedWorkingSide: advanced.activeSide,
    });
  }, [exercise.exercise_id, exercise.assignment?.laterality]);

  const getLatestSessionSnapshot = useCallback(() => ({
    repetitionMetrics: [...repetitionMetricsRef.current],
    bilateralWorkflow: bilateralWorkflowRef.current,
    allViolations: [...ruleStateRef.current.allViolations],
    lockedWorkingSide:
      bilateralWorkflowRef.current.mode === 'SEQUENTIAL_BILATERAL'
        ? ('bilateral' as const)
        : (workingSideLockRef.current?.lockedWorkingSide ?? lockedWorkingSide),
  }), [lockedWorkingSide]);

  const markSessionCompleted = useCallback(() => {
    coachAdapter.stop();
    setSessionState('completed');
  }, [coachAdapter]);

  const buildSessionAssessmentReport = useCallback(
    (postSessionPain: number): SessionAssessmentReport => {
      const nowMs = Date.now();
      const durationSeconds = Math.max(
        1,
        Math.round((nowMs - sessionStartedMsRef.current) / 1000),
      );
      const preds = [...onnxPredictionsHistoryRef.current];
      const meanPred =
        preds.length > 0
          ? Number(
              (
                preds.reduce((acc, p) => acc + p.score, 0) / preds.length
              ).toFixed(4),
            )
          : null;
      const latestPred = preds.length > 0 ? preds[preds.length - 1].score : null;
      const stats = trackingStatsRef.current;
      const avgConf =
        stats.totalFrames > 0
          ? Number((stats.confidenceSum / stats.totalFrames).toFixed(3))
          : 0;
      const mapping = getMobiPhysioExerciseByAppId(exercise.exercise_id);
      const mobiV2Mapping = getMobiPhysioV2ExerciseByAppId(exercise.exercise_id);
      const mobiV2Preds = [...mobiphysioV2PredictionsHistoryRef.current];
      const mobiV2MeanProb =
        mobiV2Preds.length > 0
          ? Number(
              (
                mobiV2Preds.reduce((acc, p) => acc + p.probability, 0) /
                mobiV2Preds.length
              ).toFixed(4),
            )
          : null;
      const mobiV2MeanEaaq =
        mobiV2Preds.length > 0
          ? Number(
              (
                mobiV2Preds.reduce((acc, p) => acc + p.eaaq_score, 0) /
                mobiV2Preds.length
              ).toFixed(2),
            )
          : null;
      const mobiV2Latest =
        mobiV2Preds.length > 0 ? mobiV2Preds[mobiV2Preds.length - 1] : null;
      const mobiV2CorrectCount = mobiV2Preds.filter(
        p => p.prediction === 'correct',
      ).length;
      const mobiV2IncorrectCount = mobiV2Preds.length - mobiV2CorrectCount;

      const rehab246Mapping = getRehab246ExerciseByAppId(exercise.exercise_id);
      const r246Preds = [...rehab246PredictionsHistoryRef.current];
      const r246MeanProb =
        r246Preds.length > 0
          ? Number(
              (
                r246Preds.reduce((acc, p) => acc + p.probability, 0) /
                r246Preds.length
              ).toFixed(4),
            )
          : null;
      const r246LatestPred =
        r246Preds.length > 0
          ? r246Preds[r246Preds.length - 1].prediction
          : null;
      const r246CorrectCount = r246Preds.filter(
        p => p.prediction === 'correct',
      ).length;
      const r246IncorrectCount = r246Preds.length - r246CorrectCount;

      return {
        session_id: sessionId,
        exercise_id: exercise.exercise_id,
        exercise_name: exercise.name,
        is_mobiphysio_model_supported: mapping !== null,
        onnx_exercise_id: mapping ? mapping.onnxExerciseId : null,
        is_rehab246_model_supported: rehab246Mapping !== null,
        rehab246_paper_exercise_code: rehab246Mapping
          ? rehab246Mapping.paperAnnotation.paperExerciseCode
          : null,
        mobiphysio_paper_exercise_code: mobiV2Mapping
          ? mobiV2Mapping.paperExerciseCode
          : null,
        protocol_version: activeProtocol?.protocol_version ?? null,
        protocol_approval_status: activeProtocol?.approval_status ?? 'not_applicable',
        approving_therapist_id: activeProtocol?.approving_therapist_id ?? null,
        duration_seconds: durationSeconds,
        pause_count: pauseCountRef.current,
        completed_reps: ruleStateRef.current.repCount,
        incomplete_reps: ruleStateRef.current.rejectedCount,
        model_assessment: {
          model_name: MOBIPHYSIO_QUALITY_MODEL_CONFIG.MODEL_NAME,
          is_clinically_validated: false,
          predictions: preds,
          mean_predicted_score: meanPred,
          latest_predicted_score: latestPred,
        },
        ...(rehab246Mapping
          ? {
              rehab246_assessment: {
                model_name: REHAB246_MODEL_CONFIG.MODEL_NAME,
                model_version: REHAB246_MODEL_CONFIG.MODEL_VERSION,
                paper_exercise_code:
                  rehab246Mapping.paperAnnotation.paperExerciseCode,
                is_clinically_validated: false as const,
                threshold: REHAB246_MODEL_CONFIG.CLASSIFICATION_THRESHOLD,
                predictions: r246Preds,
                mean_correctness_probability: r246MeanProb,
                latest_prediction: r246LatestPred,
                correct_count: r246CorrectCount,
                incorrect_count: r246IncorrectCount,
              },
            }
          : {}),
        ...(mobiV2Mapping
          ? {
              mobiphysio_v2_assessment: {
                model_name: MOBIPHYSIO_V2_MODEL_CONFIG.MODEL_NAME,
                model_version: MOBIPHYSIO_V2_MODEL_CONFIG.MODEL_VERSION,
                paper_exercise_code: mobiV2Mapping.paperExerciseCode,
                is_clinically_validated: false as const,
                threshold: MOBIPHYSIO_V2_MODEL_CONFIG.CLASSIFICATION_THRESHOLD,
                classification_cutoff_eaaq: mobiV2Mapping.classificationCutoffEaaq,
                predictions: mobiV2Preds.map(p => ({
                  probability: p.probability,
                  prediction: p.prediction,
                  eaaq_score: p.eaaq_score,
                  primary_factors_avg_pct: p.primary_factors_avg_pct,
                  control_factors_avg_pct: p.control_factors_avg_pct,
                  valid_frames: p.valid_frames,
                  latency_ms: p.latency_ms,
                  timestamp_ms: p.timestamp_ms,
                })),
                mean_correctness_probability: mobiV2MeanProb,
                mean_eaaq_score: mobiV2MeanEaaq,
                latest_prediction: mobiV2Latest?.prediction ?? null,
                latest_eaaq_score: mobiV2Latest?.eaaq_score ?? null,
                latest_eaaq_subscores: mobiV2Latest?.eaaq_subscores ?? null,
                correct_count: mobiV2CorrectCount,
                incorrect_count: mobiV2IncorrectCount,
              },
            }
          : {}),
        rule_observations: {
          approved_rule_violations: guidanceEngineRef.current
            .getViolationHistory()
            .map(v => ({
              rule_id: v.ruleId,
              rule_name: v.ruleName,
              severity: v.severity,
              measured_value: v.measuredValue,
              approved_threshold: v.approvedThreshold,
              units: v.units,
              movement_phase: v.movementPhase,
              requires_therapist_review: v.requiresTherapistReview,
              timestamp_ms: v.timestampMs,
            })),
          guidance_delivered: guidanceEngineRef.current
            .getGuidanceHistory()
            .map(g => ({
              rule_id: g.ruleId,
              severity: g.severity,
              text_en: g.textEn,
              text_ur: g.textUr,
              language: g.language,
              timestamp_ms: g.timestampMs,
            })),
        },
        tracking_quality: {
          total_frames: stats.totalFrames,
          reliable_frames: stats.reliableFrames,
          insufficient_tracking_frames: stats.insufficientTrackingFrames,
          average_confidence: avgConf,
        },
        patient_reported: {
          post_session_pain: postSessionPain,
          discomfort_reported: discomfortReportsRef.current.length > 0,
          discomfort_reports: [...discomfortReportsRef.current],
        },
      };
    },
    [activeProtocol, exercise.exercise_id, exercise.name, sessionId],
  );

  // Reset rolling 144-frame ONNX sequence buffer & guidance engine on exercise/session switch and initialize model once
  useEffect(() => {
    onnxGenerationRef.current += 1;
    const currentGen = onnxGenerationRef.current;
    onnxInFlightRef.current = false;
    lastOnnxInferenceMsRef.current = 0;
    lastReportedBufferCountRef.current = 0;
    onnxSequenceBufferRef.current.reset(exercise.exercise_id);
    mobiphysioV2BufferRef.current = [];
    lastMobiphysioV2InferenceMsRef.current = 0;
    mobiphysioV2PredictionsHistoryRef.current = [];
    rehab246BufferRef.current = [];
    rehab246BaselineFramesRef.current = [];
    rehab246RepFramesRef.current = [];
    rehab246GenerationRef.current += 1;
    rehab246EvalSeqRef.current = 0;
    rehab246AttemptSeqRef.current = 0;
    recordedAttemptIdsRef.current.clear();
    rehab246StabilityRef.current = createInitialRehab246StabilitySnapshot(
      rehab246GenerationRef.current,
    );
    lastRehab246InferenceMsRef.current = 0;
    rehab246PredictionsHistoryRef.current = [];
    sequenceBufferRef.current = [];
    activeRepFramesRef.current = [];
    const freshRuleState = createInitialRuleEngineState(1, exercise.exercise_id);
    ruleStateRef.current = freshRuleState;
    setRuleState(freshRuleState);
    setRepetitionMetrics([]);
    guidanceEngineRef.current.reset();
    previousAnalysisRef.current = null;
    onnxPredictionsHistoryRef.current = [];
    sessionStartedMsRef.current = Date.now();
    pauseCountRef.current = 0;
    discomfortReportsRef.current = [];
    trackingStatsRef.current = {
      totalFrames: 0,
      reliableFrames: 0,
      insufficientTrackingFrames: 0,
      confidenceSum: 0,
    };
    setLatestAnalysis(null);
    setLatestGuidance(null);
    setDiscomfortBanner(null);
    setSessionState('ready');

    const r246Mapping = getRehab246ExerciseByAppId(exercise.exercise_id);
    if (r246Mapping) {
      const initR246 = rehab246Service.initialize();
      setRehab246State(
        initR246.success
          ? createInitialRehab246State(exercise.exercise_id)
          : {
              ...createInitialRehab246State(exercise.exercise_id),
              status: 'error',
              errorMessage:
                initR246.errorMessage ?? 'Unable to load REHAB24-6 model weights.',
            },
      );
    } else {
      setRehab246State(createInitialRehab246State(exercise.exercise_id));
    }

    const mobiV2Mapping = getMobiPhysioV2ExerciseByAppId(exercise.exercise_id);
    if (mobiV2Mapping) {
      const initV2 = mobiphysioV2Service.initialize();
      setMobiphysioV2State(
        initV2.success
          ? createInitialMobiPhysioV2State(exercise.exercise_id)
          : {
              ...createInitialMobiPhysioV2State(exercise.exercise_id),
              status: 'error',
              errorMessage:
                initV2.errorMessage ??
                'Unable to load MobiPhysio v2 biomechanical model weights.',
            },
      );
    } else {
      setMobiphysioV2State(createInitialMobiPhysioV2State(exercise.exercise_id));
    }

    stage1BufferRef.current = [];
    stage1TrackerRef.current.reset();
    stage1MismatchActiveRef.current = false;
    lastStage1InferenceMsRef.current = 0;
    const stage1Mapping = getStage1ExerciseByAppId(exercise.exercise_id);
    if (stage1Mapping) {
      const initStage1 = stage1Service.initialize();
      setStage1GuardState(
        initStage1.success
          ? createInitialStage1GuardState(exercise.exercise_id)
          : {
              ...createInitialStage1GuardState(exercise.exercise_id),
              status: 'error',
              errorMessage:
                initStage1.errorMessage ??
                'Unable to load Stage 1 exercise recognition model.',
            },
      );
    } else {
      setStage1GuardState(createInitialStage1GuardState(exercise.exercise_id));
    }

    const mapping = getMobiPhysioExerciseByAppId(exercise.exercise_id);
    if (!mapping) {
      setOnnxQualityState(createInitialOnnxQualityState(exercise.exercise_id, false));
      return;
    }

    if (onnxService.isInitialized()) {
      setOnnxQualityState(createInitialOnnxQualityState(exercise.exercise_id, true));
      return;
    }

    setOnnxQualityState(createInitialOnnxQualityState(exercise.exercise_id, false));
    void onnxService.initialize().then(initRes => {
      if (onnxGenerationRef.current !== currentGen) {
        return;
      }
      if (initRes.success) {
        setOnnxQualityState(prev => ({
          ...prev,
          status: prev.rawPredictedScore !== null ? 'ready' : 'buffering',
          errorMessage: null,
        }));
      } else {
        setOnnxQualityState(prev => ({
          ...prev,
          status: 'error',
          errorMessage:
            initRes.errorMessage ?? 'Unable to initialize ONNX quality model.',
        }));
      }
    });

    return () => {
      onnxGenerationRef.current += 1;
      onnxInFlightRef.current = false;
    };
  }, [exercise.exercise_id, sessionId, onnxService, mobiphysioV2Service, rehab246Service, stage1Service]);

  const resetOnnxQualitySequence = useCallback(() => {
    onnxSequenceBufferRef.current.reset(exercise.exercise_id);
    lastReportedBufferCountRef.current = 0;
    lastOnnxInferenceMsRef.current = 0;
    setOnnxQualityState(prev => ({
      ...prev,
      bufferedFrames: 0,
      status: prev.isSupportedExercise
        ? onnxService.isInitialized()
          ? prev.rawPredictedScore !== null
            ? 'ready'
            : 'buffering'
          : prev.status
        : 'unsupported',
    }));
  }, [exercise.exercise_id, onnxService]);

  // Initialize tracker with initialLockedPersonId if provided
  if (initialLockedPersonId && trackerRef.current.getLockedTrackId() !== initialLockedPersonId) {
    trackerRef.current.lockTrack(initialLockedPersonId);
  }

  /**
   * Explicitly locks tracking to a specific tracked person.
   */
  const lockTrack = useCallback((trackId: string) => {
    trackerRef.current.lockTrack(trackId);
    setLockedPersonId(trackId);
    setFocusStatus('explicit_locked');
  }, []);

  /**
   * Unlocks tracking so any single person can be auto-tracked or re-selected.
   */
  const unlockTrack = useCallback(() => {
    trackerRef.current.unlock();
    setLockedPersonId(null);
    setFocusStatus('unlocked');
  }, []);

  /**
   * Allows the patient to tap their body on the live camera preview when multiple people are visible (Section 10.2).
   */
  const selectPatientByTap = useCallback(
    (candidates: DetectedPersonCandidate[], tapX: number, tapY: number) => {
      const activeCandidates = trackedPeople.length > 0 ? trackedPeople : candidates;
      const selected = findTappedPersonCandidate(activeCandidates, tapX, tapY);
      if (selected) {
        trackerRef.current.lockTrack(selected.personId);
        setLockedPersonId(selected.personId);
        setFocusStatus('explicit_locked');
        return selected.personId;
      }
      return null;
    },
    [trackedPeople],
  );

  /**
   * Ingests a camera frame's detected person candidates from MediaPipe Pose Landmarker or native Apple Vision.
   */
  const ingestCameraPoseCandidates = useCallback(
    async (
      candidates: DetectedPersonCandidate[],
      brightness: number = 0.72,
      sharpness: number = 0.8,
      timestampMs: number = Date.now(),
    ) => {
      if (isPausedByUser) {
        return;
      }

      frameCounterRef.current += 1;
      const frameIdx = frameCounterRef.current;

      // Update multi-person persistent tracker
      const trackerResult = trackerRef.current.update(candidates, timestampMs);
      setTrackedPeople(trackerResult.trackedPeople);
      setFocusStatus(trackerResult.focusStatus);

      const locked = trackerResult.lockedPerson;

      if (!candidates || candidates.length === 0 || !locked || trackerResult.focusStatus === 'lost') {
        consecutiveMissingRef.current += 1;
        setCurrentFrame(null);
        sequenceBufferRef.current = []; // Clear sequence buffer: no stale frames interpolated across absences
        const isR246Ex = Boolean(getRehab246ExerciseByAppId(exercise.exercise_id));
        const maxAllowedMissingFrames = isR246Ex
          ? (rehab246GraceFrames ?? REHAB246_DEFAULT_TRACKING_GRACE_FRAMES)
          : CAPTURE_QUALITY_CONSTANTS.MAX_SHORT_GAP_FRAMES;
        const shouldResetCycle =
          trackerResult.focusStatus === 'lost' ||
          consecutiveMissingRef.current > maxAllowedMissingFrames;

        if (!isR246Ex || shouldResetCycle) {
          activeRepFramesRef.current = []; // Clear rep buffer on genuine loss
          if (
            rehab246BufferRef.current.length > 0 ||
            rehab246RepFramesRef.current.length > 0 ||
            rehab246BaselineFramesRef.current.length > 0
          ) {
            rehab246BufferRef.current = [];
            rehab246RepFramesRef.current = [];
            rehab246BaselineFramesRef.current = [];
            setRehab246State(prev =>
              prev.isSupportedExercise
                ? {
                    ...prev,
                    bufferedFrames: 0,
                    liveFormScore: null,
                    displayedFormScore: prev.lockedFormScore,
                  }
                : prev,
            );
          }
        }
        if (onnxSequenceBufferRef.current.length > 0) {
          onnxSequenceBufferRef.current.markTrackingLost(); // Prevent stale landmarks across frame exits
          lastReportedBufferCountRef.current = 0;
          setOnnxQualityState(prev =>
            prev.isSupportedExercise
              ? { ...prev, bufferedFrames: 0 }
              : prev,
          );
        }
        // REHAB24-6 buffers are handled above with the occlusion grace period (local fix).
        if (mobiphysioV2BufferRef.current.length > 0) {
          mobiphysioV2BufferRef.current = [];
          setMobiphysioV2State(prev =>
            prev.isSupportedExercise ? { ...prev, bufferedFrames: 0 } : prev,
          );
        }
        if (stage1BufferRef.current.length > 0) {
          stage1BufferRef.current = [];
          stage1TrackerRef.current.reset();
          stage1MismatchActiveRef.current = false;
          setStage1GuardState(prev =>
            prev.isSupportedExercise
              ? {
                  ...prev,
                  status: 'buffering',
                  bufferedFrames: 0,
                  consecutiveMatches: 0,
                  isMismatchActive: false,
                }
              : prev,
          );
        }
        trackingStatsRef.current.totalFrames += 1;
        trackingStatsRef.current.insufficientTrackingFrames += 1;
        coachAdapter.stop();
        setSessionState('insufficient_tracking');
        setLatestAnalysis(null);
        const gate = evaluateCaptureQualityGate(null, exercise, {
          brightness,
          sharpness,
          detectedPeopleCount: candidates ? candidates.length : 0,
          patientSelected: trackerResult.focusStatus === 'lost' || Boolean(lockedPersonId),
          selectedPersonId: lockedPersonId,
          consecutiveMissingRequiredFrames: consecutiveMissingRef.current,
        });
        setQualityStatus(gate);
        if (shouldResetCycle) {
          const resetState = resetPendingRepetitionCycle(ruleStateRef.current, {
            isPausedByQualityGate: true,
            activeCueEn: gate.guidanceMessageEn,
            activeCueUr: gate.guidanceMessageUr,
          });
          ruleStateRef.current = resetState;
          setRuleState(resetState);
        }
        return;
      }

      setLockedPersonId(locked.trackId);

      const frameId = locked.frameIndex || frameIdx;

      const rawNormalized = normalizeToCommon17Joints(
        locked.rawLandmarks,
        poseSource,
        frameId,
        timestampMs,
        locked.trackId,
        0.10,
        undefined,
        locked.namedJoints,
      );

      // Append to rolling buffer and run bounded short-gap interpolation (<= 4 frames)
      const nextBuffer = [...sequenceBufferRef.current.slice(-29), rawNormalized];
      const interpolatedBuffer = interpolateShortPoseGaps(nextBuffer);
      sequenceBufferRef.current = interpolatedBuffer;
      const latestFrame = interpolatedBuffer[interpolatedBuffer.length - 1];
      setCurrentFrame(latestFrame);

      // Check if any required joint is still missing after bounded short-gap interpolation
      const anyRequiredMissing = exercise.required_joints.some(
        j => latestFrame.joints[j]?.isMissing,
      );
      if (anyRequiredMissing) {
        consecutiveMissingRef.current += 1;
      } else {
        consecutiveMissingRef.current = 0;
      }

      const gate = evaluateCaptureQualityGate(latestFrame, exercise, {
        brightness,
        sharpness,
        detectedPeopleCount: candidates.length,
        patientSelected: true,
        selectedPersonId: locked.trackId,
        consecutiveMissingRequiredFrames: consecutiveMissingRef.current,
      });
      setQualityStatus(gate);

      // Do not begin calibration-driven exercise evaluation or model inference until
      // a unilateral prescription has a valid authoritative anatomical working side.
      if (!effectiveConfirmed && lateralityPolicy.mode === 'single-limb') {
        activeRepFramesRef.current = [];
        setLatestAnalysis(null);
        setLatestGuidance(null);
        setSessionState('ready');
        return;
      }

      const validCount = Object.values(latestFrame.joints).filter(j => !j.isMissing).length;
      if (frameIdx % 30 === 0) {
        console.log(
          `[Stage D-Tracking] Frame #${frameIdx}: matched=${locked.trackId}, validJoints=${validCount}/17, qualityGateReady=${gate.isReady}, focus=${trackerResult.focusStatus}`,
        );
      }

      // Accumulate frames for the current repetition sequence
      activeRepFramesRef.current.push(latestFrame);

      // Accumulate validated frames in 144-frame rolling buffer for MobiPhysio ONNX quality regression
      // Runs asynchronously at a controlled cadence; never blocks camera or interferes with rep counting
      const mobiphysioMapping = getMobiPhysioExerciseByAppId(exercise.exercise_id);
      if (mobiphysioMapping) {
        const pushRes = onnxSequenceBufferRef.current.push(
          latestFrame,
          exercise.exercise_id,
        );

        const shouldUpdateCount =
          pushRes.didReset ||
          pushRes.bufferedFrames === 0 ||
          pushRes.bufferedFrames === pushRes.requiredFrames ||
          Math.abs(pushRes.bufferedFrames - lastReportedBufferCountRef.current) >= 6;

        if (shouldUpdateCount) {
          lastReportedBufferCountRef.current = pushRes.bufferedFrames;
          setOnnxQualityState(prev => ({
            ...prev,
            bufferedFrames: pushRes.bufferedFrames,
          }));
        }

        const cadenceElapsed =
          lastOnnxInferenceMsRef.current === 0 ||
          timestampMs - lastOnnxInferenceMsRef.current >= onnxInferenceIntervalMs;

        if (
          pushRes.isReady &&
          cadenceElapsed &&
          onnxService.isInitialized() &&
          !onnxService.isInferenceBusy() &&
          !onnxInFlightRef.current
        ) {
          let builtTensor = null;
          try {
            builtTensor = onnxSequenceBufferRef.current.buildTensor();
          } catch (prepErr) {
            const prepMsg =
              prepErr instanceof Error
                ? prepErr.message
                : 'Failed to prepare 144-frame pose tensor.';
            setOnnxQualityState(prev => ({
              ...prev,
              status: 'error',
              errorMessage: prepMsg,
            }));
          }

          if (builtTensor) {
            onnxInFlightRef.current = true;
            lastOnnxInferenceMsRef.current = timestampMs;
            const runGen = onnxGenerationRef.current;

            // Keep last valid score visible while running a fresh inference
            setOnnxQualityState(prev => ({
              ...prev,
              bufferedFrames: pushRes.bufferedFrames,
              isInferring: true,
            }));

            void onnxService
              .predictQualityScore({
                poseSequence: builtTensor.data,
                dims: builtTensor.dims,
                onnxExerciseId: builtTensor.onnxExerciseId,
              })
              .then(pred => {
                onnxInFlightRef.current = false;
                if (onnxGenerationRef.current !== runGen) {
                  return;
                }
                if (pred.success && pred.predictedQualityScore !== null) {
                  onnxPredictionsHistoryRef.current.push({
                    score: pred.predictedQualityScore,
                    latency_ms: pred.latencyMs,
                    timestamp_ms: Date.now(),
                  });
                  setOnnxQualityState(prev => ({
                    ...prev,
                    status: 'ready',
                    isInferring: false,
                    rawPredictedScore: pred.predictedQualityScore,
                    lastLatencyMs: pred.latencyMs,
                    lastUpdatedAtMs: Date.now(),
                    errorMessage: null,
                  }));
                } else if (pred.errorCode !== 'INFERENCE_IN_PROGRESS') {
                  setOnnxQualityState(prev => ({
                    ...prev,
                    status: 'error',
                    isInferring: false,
                    lastLatencyMs: pred.latencyMs,
                    errorMessage:
                      pred.errorMessage ?? 'ONNX quality inference failed.',
                  }));
                } else {
                  setOnnxQualityState(prev => ({
                    ...prev,
                    isInferring: false,
                  }));
                }
              })
              .catch(err => {
                onnxInFlightRef.current = false;
                if (onnxGenerationRef.current !== runGen) {
                  return;
                }
                setOnnxQualityState(prev => ({
                  ...prev,
                  status: 'error',
                  isInferring: false,
                  errorMessage:
                    err instanceof Error
                      ? err.message
                      : 'ONNX quality inference failed.',
                }));
              });
          }
        }
      }

      // Stage 1 Exercise Recognition Verification Guard (8 harmonized exercises, 2-window stability @ >= 0.75)
      const stage1Mapping = getStage1ExerciseByAppId(exercise.exercise_id);
      if (stage1Mapping) {
        const torsoPresent =
          !latestFrame.joints.left_shoulder?.isMissing &&
          !latestFrame.joints.right_shoulder?.isMissing &&
          !latestFrame.joints.left_hip?.isMissing &&
          !latestFrame.joints.right_hip?.isMissing;

        if (torsoPresent) {
          if (
            stage1BufferRef.current.length >=
            STAGE1_MODEL_CONFIG.MAX_BUFFER_FRAMES
          ) {
            stage1BufferRef.current.shift();
          }
          stage1BufferRef.current.push(latestFrame);
          const s1Len = stage1BufferRef.current.length;
          const s1Min = STAGE1_MODEL_CONFIG.MIN_LIVE_FRAMES;
          const s1IntervalMs = Math.min(onnxInferenceIntervalMs, 1500);
          const s1CadenceElapsed =
            lastStage1InferenceMsRef.current === 0 ||
            timestampMs - lastStage1InferenceMsRef.current >= s1IntervalMs;

          if (s1Len >= s1Min && s1CadenceElapsed) {
            lastStage1InferenceMsRef.current = timestampMs;
            const s1Pred = stage1Service.predictFromPoseFrames(
              stage1BufferRef.current,
              { confidenceThreshold: STAGE1_MODEL_CONFIG.CONFIDENCE_THRESHOLD },
            );
            const snap = stage1TrackerRef.current.evaluateForAssignedExercise(
              s1Pred,
              exercise.exercise_id,
            );
            const isMismatch = snap.verdict === 'mismatch';
            stage1MismatchActiveRef.current = isMismatch;

            setStage1GuardState(prev => ({
              ...prev,
              status:
                snap.verdict === 'verified'
                  ? 'verified'
                  : snap.verdict === 'mismatch'
                    ? 'mismatch'
                    : snap.verdict === 'error'
                      ? 'error'
                      : 'scanning',
              bufferedFrames: s1Len,
              detectedExerciseKey:
                snap.confirmedExerciseKey ?? s1Pred.topCandidateExercise,
              detectedAppExerciseId:
                snap.confirmedAppExerciseId ?? s1Pred.topCandidateAppExerciseId,
              detectedDisplayNameEn:
                snap.confirmedDisplayNameEn ?? s1Pred.displayNameEn,
              detectedDisplayNameUr:
                snap.confirmedDisplayNameUr ?? s1Pred.displayNameUr,
              confidence: snap.confirmedConfidence ?? s1Pred.confidence,
              consecutiveMatches: snap.consecutiveMatches,
              isMismatchActive: isMismatch,
              lastLatencyMs: s1Pred.latencyMs,
              lastUpdatedAtMs: Date.now(),
              errorMessage: s1Pred.success ? null : (s1Pred.errorMessage ?? null),
            }));
          } else if (s1Len === 1 || s1Len % 5 === 0 || s1Len === s1Min) {
            setStage1GuardState(prev => ({
              ...prev,
              bufferedFrames: s1Len,
            }));
          }
        }
      }

      // Accumulate validated frames for MobiPhysio v2 Correct/Incorrect + EAAQ biomechanical model (E01, E03, E05, E07, E08)
      const mobiV2Mapping = getMobiPhysioV2ExerciseByAppId(exercise.exercise_id);
      if (mobiV2Mapping && !stage1MismatchActiveRef.current) {
        // Side-profile exercises may occlude the far-side shoulder/hip;
        // accept either complete side so temporal buffering stays responsive.
        const leftTorsoReady =
          !latestFrame.joints.left_shoulder?.isMissing &&
          !latestFrame.joints.left_hip?.isMissing;
        const rightTorsoReady =
          !latestFrame.joints.right_shoulder?.isMissing &&
          !latestFrame.joints.right_hip?.isMissing;
        const torsoReady = leftTorsoReady || rightTorsoReady;

        if (torsoReady && latestFrame.timestampMs > lastMobiphysioV2FrameTsRef.current) {
          lastMobiphysioV2FrameTsRef.current = latestFrame.timestampMs;
          if (
            mobiphysioV2BufferRef.current.length >=
            MOBIPHYSIO_V2_MODEL_CONFIG.SEQUENCE_LENGTH
          ) {
            mobiphysioV2BufferRef.current.shift();
          }
          mobiphysioV2BufferRef.current.push(latestFrame);
          const bufLen = mobiphysioV2BufferRef.current.length;
          const minNeeded =
            MOBIPHYSIO_V2_MODEL_CONFIG.MIN_VALID_FRAMES_FOR_INFERENCE;
          const effectiveIntervalMs = Math.min(onnxInferenceIntervalMs, 600);
          const cadenceElapsed =
            lastMobiphysioV2InferenceMsRef.current === 0 ||
            timestampMs - lastMobiphysioV2InferenceMsRef.current >=
              effectiveIntervalMs;

          if (bufLen >= minNeeded && cadenceElapsed) {
            lastMobiphysioV2InferenceMsRef.current = timestampMs;
            const framesSnapshot = [...mobiphysioV2BufferRef.current];
            const evalSeq = ++mobiphysioV2EvalSeqRef.current;
            const targetExId = exercise.exercise_id;

            // Run MobiPhysio v2 asynchronously so repetition-state updates & camera rendering
            // are never blocked, and drop stale out-of-order results via monotonic evalSeq.
            void Promise.resolve().then(() => {
              if (mobiphysioV2EvalSeqRef.current !== evalSeq) {
                return;
              }
              const pred = mobiphysioV2Service.predictForAppExerciseFrames({
                appExerciseId: targetExId,
                frames: framesSnapshot,
                minValidFrames: minNeeded,
              });
              if (mobiphysioV2EvalSeqRef.current !== evalSeq) {
                return;
              }
              if (
                pred.success &&
                pred.prediction !== null &&
                pred.correctnessProbability !== null &&
                pred.predictedEaaqScore !== null
              ) {
                mobiphysioV2PredictionsHistoryRef.current.push({
                  probability: pred.correctnessProbability,
                  prediction: pred.prediction,
                  eaaq_score: pred.predictedEaaqScore,
                  primary_factors_avg_pct: pred.primaryFactorsAvgPct,
                  control_factors_avg_pct: pred.controlFactorsAvgPct,
                  eaaq_subscores: pred.eaaqSubscores,
                  valid_frames: pred.validFrameCount,
                  latency_ms: pred.latencyMs,
                  timestamp_ms: Date.now(),
                });
                setMobiphysioV2State(prev => ({
                  ...prev,
                  status: 'ready',
                  bufferedFrames: bufLen,
                  prediction: pred.prediction,
                  correctnessProbability: pred.correctnessProbability,
                  correctnessPercent: pred.correctnessPercent,
                  classificationCutoffEaaq: pred.classificationCutoffEaaq,
                  predictedEaaqScore: pred.predictedEaaqScore,
                  eaaqSubscores: pred.eaaqSubscores,
                  primaryFactorsAvgPct: pred.primaryFactorsAvgPct,
                  controlFactorsAvgPct: pred.controlFactorsAvgPct,
                  lastLatencyMs: pred.latencyMs,
                  lastUpdatedAtMs: Date.now(),
                  errorMessage: null,
                }));
              } else {
                setMobiphysioV2State(prev => ({
                  ...prev,
                  status: 'error',
                  bufferedFrames: bufLen,
                  errorMessage:
                    pred.errorMessage ??
                    'MobiPhysio v2 biomechanical inference failed.',
                }));
              }
            });
          } else if (bufLen === 1 || bufLen % 3 === 0 || bufLen === minNeeded) {
            setMobiphysioV2State(prev => ({
              ...prev,
              bufferedFrames: bufLen,
            }));
          }
        }
      }

      // Track lower-body frame readiness for REHAB24-6 (Ex4 #6, Ex6 #7, Ex5 #9).
      // CRITICAL STABILITY INVARIANT: Never run rolling-window inference over idle/partial
      // frames to overwrite locked repetition results. REHAB24-6 inference runs strictly
      // on each cleanly segmented repetition at cycle completion (below).
      const activeFrameWorkingSide =
        bilateralWorkflowRef.current.mode === 'SEQUENTIAL_BILATERAL'
          ? bilateralWorkflowRef.current.activeSide
          : lockedWorkingSide;

      const rehab246Mapping = getRehab246ExerciseByAppId(exercise.exercise_id);
      const rehab246LowerBodyReady = Boolean(
        rehab246Mapping &&
          !stage1MismatchActiveRef.current &&
          (exercise.exercise_id === 9 &&
          (activeFrameWorkingSide === 'left' || activeFrameWorkingSide === 'right')
            ? !latestFrame.joints[`${activeFrameWorkingSide}_hip`]?.isMissing &&
              !latestFrame.joints[`${activeFrameWorkingSide}_knee`]?.isMissing &&
              !latestFrame.joints[`${activeFrameWorkingSide}_ankle`]?.isMissing
            : !latestFrame.joints.left_hip?.isMissing &&
              !latestFrame.joints.right_hip?.isMissing &&
              !latestFrame.joints.left_knee?.isMissing &&
              !latestFrame.joints.right_knee?.isMissing &&
              !latestFrame.joints.left_ankle?.isMissing &&
              !latestFrame.joints.right_ankle?.isMissing),
      );

      // Run exercise-specific movement analyzer & therapist-approved guidance engine (5 MobiPhysio + 3 REHAB24-6)
      trackingStatsRef.current.totalFrames += 1;
      const frameJointsArr = Object.values(latestFrame.joints);
      const frameAvgConf =
        frameJointsArr.length > 0
          ? frameJointsArr.reduce((acc, j) => acc + j.confidence, 0) /
            frameJointsArr.length
          : 0;
      trackingStatsRef.current.confidenceSum += frameAvgConf;

      let approvedGuidanceEmitted = false;
      if (activeProtocol) {
        const analysis = analyzeSupportedExerciseFrame({
          frame: latestFrame,
          appExerciseId: exercise.exercise_id,
          protocolOverride: activeProtocol,
          recentFrames: sequenceBufferRef.current,
          previousResult: previousAnalysisRef.current,
          workingSide: activeFrameWorkingSide ?? undefined,
          targetAngleDeg: activeTargetRangeDegRef.current,
        });

        if (analysis) {
          previousAnalysisRef.current = analysis;
          setLatestAnalysis(analysis);

          if (!analysis.isReliable) {
            trackingStatsRef.current.insufficientTrackingFrames += 1;
            coachAdapter.stop();
            setSessionState('insufficient_tracking');
          } else {
            trackingStatsRef.current.reliableFrames += 1;
          }

          const guidanceOut = guidanceEngineRef.current.evaluate({
            analysis,
            protocol: activeProtocol,
            language,
          });
          setLatestGuidance(guidanceOut);

          if (guidanceOut.requiresSessionPause) {
            setIsPausedByUser(true);
            setSessionState('paused');
          } else if (guidanceOut.activeCorrection && analysis.isReliable) {
            setSessionState('guidance_required');
          } else if (analysis.isReliable) {
            setSessionState(
              analysis.movementPhase === 'READY' ? 'tracking' : 'exercise_active',
            );
          }

          if (guidanceOut.shouldNotify && guidanceOut.activeCorrection) {
            approvedGuidanceEmitted = true;
            void coachAdapter.deliverApprovedGuidance({
              exerciseNameEn: activeProtocol.exercise_name_en,
              exerciseNameUr: activeProtocol.exercise_name_ur,
              movementPhase: analysis.movementPhase,
              violation: guidanceOut.activeCorrection,
              language,
              isTrackingReliable: analysis.isReliable,
              isSessionPaused: isPausedByUser,
            });
          }
        }
      } else {
        if (!gate.isReady) {
          trackingStatsRef.current.insufficientTrackingFrames += 1;
          setSessionState('insufficient_tracking');
        } else {
          trackingStatsRef.current.reliableFrames += 1;
          setSessionState(
            ruleStateRef.current.phase === 'REST' ? 'tracking' : 'exercise_active',
          );
        }
      }

      // Auto-advance bilateral side/set transition once cooldown elapses; block rep counting during transition
      const wfBeforeFrame = bilateralWorkflowRef.current;
      if (!effectiveConfirmed) {
        return;
      }
      if (
        wfBeforeFrame.mode === 'SEQUENTIAL_BILATERAL' &&
        (wfBeforeFrame.phase === 'TRANSITION_TO_RIGHT' ||
          wfBeforeFrame.phase === 'SET_COMPLETE_TRANSITION')
      ) {
        if (timestampMs >= wfBeforeFrame.transitionCooldownUntilMs) {
          continueBilateralTransition(timestampMs);
        } else {
          return;
        }
      }
      if (
        wfBeforeFrame.mode === 'SEQUENTIAL_BILATERAL' &&
        wfBeforeFrame.phase === 'SESSION_COMPLETE'
      ) {
        return;
      }

      // Run separate joint-angle / state-based rule engine (FR-03)
      const prevRulePhase = ruleStateRef.current.phase;
      const targetReps =
        wfBeforeFrame.mode === 'SEQUENTIAL_BILATERAL'
          ? wfBeforeFrame.targetRepsPerSide
          : (exercise.assignment?.prescribed_reps ?? exercise.default_reps ?? 12);
      const stepOut = processFrameWithRuleEngine(
        ruleStateRef.current,
        latestFrame,
        exercise,
        activeTargetRangeDegRef.current,
        gate,
        targetReps,
        rehab246GraceFrames !== undefined
          ? { rehab246GraceFrames, workingSide: activeFrameWorkingSide }
          : { workingSide: activeFrameWorkingSide },
      );
      ruleStateRef.current = stepOut.state;
      setRuleState(stepOut.state);

      // Synchronized REHAB24-6 per-repetition frame segmentation & live form score update
      // (Ex4 #6, Ex6 #7, Ex5 #9 only; keeps locked rep evaluations completely immutable)
      if (rehab246Mapping) {
        if (stepOut.state.isPausedByQualityGate) {
          if (stepOut.state.phase === 'REST') {
            rehab246RepFramesRef.current = [];
          }
        } else if (rehab246LowerBodyReady) {
          if (prevRulePhase === 'REST' && stepOut.state.phase !== 'REST') {
            // Seed exact repetition window with up to 3 clean REST baseline frames + first active frame
            rehab246RepFramesRef.current = [
              ...rehab246BaselineFramesRef.current.slice(-3),
              latestFrame,
            ];
          } else if (stepOut.state.phase !== 'REST') {
            if (rehab246RepFramesRef.current.length < REHAB246_MODEL_CONFIG.SEQUENCE_LENGTH * 2) {
              rehab246RepFramesRef.current.push(latestFrame);
            }
          } else if (stepOut.completedRepetition) {
            // Include the final return-to-rest frame in the segmented repetition window
            if (rehab246RepFramesRef.current.length < REHAB246_MODEL_CONFIG.SEQUENCE_LENGTH * 2) {
              rehab246RepFramesRef.current.push(latestFrame);
            }
          } else {
            // Standing/resting cleanly between repetitions: maintain 3-frame baseline pre-roll only
            rehab246RepFramesRef.current = [];
            rehab246BaselineFramesRef.current = [
              ...rehab246BaselineFramesRef.current.slice(-2),
              latestFrame,
            ];
          }
        }

        if (!stepOut.completedRepetition) {
          const liveScore = stepOut.state.rehab246LiveFormScore ?? null;
          const activeBufCount =
            stepOut.state.phase !== 'REST'
              ? rehab246RepFramesRef.current.length
              : rehab246BaselineFramesRef.current.length;
          setRehab246State(prev => {
            const nextDisplayed =
              liveScore !== null ? liveScore : prev.lockedFormScore;
            if (
              prev.liveFormScore === liveScore &&
              prev.displayedFormScore === nextDisplayed &&
              prev.bufferedFrames === activeBufCount
            ) {
              return prev;
            }
            return {
              ...prev,
              bufferedFrames: activeBufCount,
              liveFormScore: liveScore,
              displayedFormScore: nextDisplayed,
            };
          });
        }
      }

      // Temporary throttled live dev telemetry (max ~1.3 Hz, non-blocking, skipped in unit tests)
      if (
        typeof __DEV__ !== 'undefined' &&
        __DEV__ &&
        typeof process?.env?.JEST_WORKER_ID === 'undefined' &&
        stepOut.state.debugTelemetry &&
        (stepOut.completedRepetition !== null ||
          timestampMs - lastTelemetryPostMsRef.current >= 750)
      ) {
        lastTelemetryPostMsRef.current = timestampMs;
        const t = stepOut.state.debugTelemetry;
        void fetch(`${apiClient.getBaseUrl()}/debug/rep-telemetry`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            ...t,
            uiRepCount: stepOut.state.repCount,
            rehab246LiveFormScore: stepOut.state.rehab246LiveFormScore ?? null,
            rehab246LockedScore: rehab246StabilityRef.current.lockedFormScore,
            rehab246LockedEvalSeq: rehab246StabilityRef.current.evaluationSeq,
            rehab246LockedPrediction: rehab246StabilityRef.current.prediction,
            completedEvent: stepOut.completedRepetition
              ? {
                  accepted: stepOut.completedRepetition.isAccepted,
                  repNo: stepOut.completedRepetition.repNo,
                  formScore: stepOut.completedRepetition.ruleFormScore,
                  reason: stepOut.completedRepetition.rejectionReasonEn ?? 'OK',
                }
              : null,
          }),
        }).catch(() => {});
      }

      // Trigger continuous bilingual voice guidance when quality gate passes and no higher-priority approved correction just fired
      if (gate.isReady && !approvedGuidanceEmitted) {
        void azureSpeechService.speakCue(
          stepOut.state.activeCueEn,
          stepOut.state.activeCueUr,
          language,
          timestampMs,
        );
      }

      if (stepOut.completedRepetition) {
        const repData = stepOut.completedRepetition;
        const repFramesSnapshot = [...activeRepFramesRef.current];
        activeRepFramesRef.current = [];

        const r246Mapping = getRehab246ExerciseByAppId(exercise.exercise_id);
        const mobiV2RepMapping = getMobiPhysioV2ExerciseByAppId(
          exercise.exercise_id,
        );
        if (r246Mapping) {
          // Use the cleanly segmented single-repetition window (3 baseline + active cycle frames)
          // to avoid idle-standing contamination. Fall back to repFramesSnapshot if shorter than 3.
          const segmentedRepFrames =
            rehab246RepFramesRef.current.length >= 3
              ? [...rehab246RepFramesRef.current]
              : repFramesSnapshot;
          rehab246RepFramesRef.current = [];
          rehab246BaselineFramesRef.current = [latestFrame];

          // Use authoritative attemptId from ruleEngine and enforce strict single-terminalization
          const attemptSeq =
            typeof repData.attemptId === 'number'
              ? repData.attemptId
              : ++rehab246AttemptSeqRef.current;
          rehab246AttemptSeqRef.current = Math.max(
            rehab246AttemptSeqRef.current,
            attemptSeq,
          );
          if (recordedAttemptIdsRef.current.has(attemptSeq)) {
            return;
          }
          recordedAttemptIdsRef.current.add(attemptSeq);

          rehab246EvalSeqRef.current += 1;
          const evalSeq = rehab246EvalSeqRef.current;
          const evalGen = rehab246GenerationRef.current;
          const frameStartMs =
            segmentedRepFrames.length > 0
              ? segmentedRepFrames[0].timestampMs
              : timestampMs;
          const frameEndMs =
            segmentedRepFrames.length > 0
              ? segmentedRepFrames[segmentedRepFrames.length - 1].timestampMs
              : timestampMs;

          // Run segmented repetition-level REHAB24-6 biomechanical correctness classification
          // synchronously & atomically upon completion so it can never arrive late or flip later.
          const repPred =
            segmentedRepFrames.length >= 3
              ? rehab246Service.predictForAppExerciseFrames({
                  appExerciseId: exercise.exercise_id,
                  frames: segmentedRepFrames,
                  minValidFrames: 3,
                })
              : null;

          if (
            repPred &&
            repPred.success &&
            repPred.correctnessProbability !== null &&
            repPred.correctnessPercent !== null &&
            repPred.prediction !== null
          ) {
            const stabilityTransition = applyRehab246EvaluationUpdate(
              rehab246StabilityRef.current,
              {
                generation: evalGen,
                expectedGeneration: rehab246GenerationRef.current,
                evaluationSeq: evalSeq,
                evaluatedRepIndex: attemptSeq,
                source: 'rep_locked',
                evaluatedTimestampMs: timestampMs,
                evaluatedFrameStartMs: frameStartMs,
                evaluatedFrameEndMs: frameEndMs,
                correctnessProbability: repPred.correctnessProbability,
                correctnessPercent: repPred.correctnessPercent,
                prediction: repPred.prediction,
                lockedFormScore: repData.ruleFormScore,
                lastAccepted: repData.isAccepted,
                lastLatencyMs: repPred.latencyMs,
              },
            );

            if (stabilityTransition.applied) {
              rehab246StabilityRef.current = stabilityTransition.next;
              lastRehab246InferenceMsRef.current = timestampMs;
              rehab246PredictionsHistoryRef.current.push({
                probability: repPred.correctnessProbability,
                prediction: repPred.prediction,
                valid_frames: repPred.validFrameCount,
                latency_ms: repPred.latencyMs,
                timestamp_ms: timestampMs,
              });
              setRehab246State(prev => ({
                ...prev,
                status: 'ready',
                bufferedFrames: segmentedRepFrames.length,
                correctnessProbability: stabilityTransition.next.correctnessProbability,
                correctnessPercent: stabilityTransition.next.correctnessPercent,
                prediction: stabilityTransition.next.prediction,
                evaluationSeq: stabilityTransition.next.evaluationSeq,
                evaluatedRepIndex: stabilityTransition.next.evaluatedRepIndex,
                isRepResultLocked: true,
                source: 'rep_locked',
                evaluatedFrameStartMs: frameStartMs,
                evaluatedFrameEndMs: frameEndMs,
                liveFormScore: null,
                lockedFormScore: repData.ruleFormScore,
                displayedFormScore: repData.ruleFormScore,
                lastAccepted: repData.isAccepted,
                lastRejectionReason: repData.isAccepted
                  ? null
                  : (repData.rejectionReasonEn ?? 'Form check failed'),
                lastLatencyMs: repPred.latencyMs,
                lastUpdatedAtMs: timestampMs,
                errorMessage: null,
              }));
            }
          } else {
            // Model inference unavailable (e.g. <3 valid frames): still lock deterministic form score
            rehab246StabilityRef.current = {
              ...rehab246StabilityRef.current,
              evaluationSeq: evalSeq,
              evaluatedRepIndex: attemptSeq,
              isRepResultLocked: true,
              source: 'rep_locked',
              evaluatedTimestampMs: timestampMs,
              evaluatedFrameStartMs: frameStartMs,
              evaluatedFrameEndMs: frameEndMs,
              lockedFormScore: repData.ruleFormScore,
              lastAccepted: repData.isAccepted,
            };
            setRehab246State(prev => ({
              ...prev,
              bufferedFrames: segmentedRepFrames.length,
              evaluationSeq: evalSeq,
              evaluatedRepIndex: attemptSeq,
              isRepResultLocked: true,
              source: 'rep_locked',
              evaluatedFrameStartMs: frameStartMs,
              evaluatedFrameEndMs: frameEndMs,
              liveFormScore: null,
              lockedFormScore: repData.ruleFormScore,
              displayedFormScore: repData.ruleFormScore,
              lastAccepted: repData.isAccepted,
              lastRejectionReason: repData.isAccepted
                ? null
                : (repData.rejectionReasonEn ?? 'Form check failed'),
              lastUpdatedAtMs: timestampMs,
            }));
          }

          const newMetric: RepetitionMetric = Object.freeze({
            metric_id: `${sessionId}-attempt-${attemptSeq}-rep-${repData.repNo}`,
            session_id: sessionId,
            rep_no: repData.repNo,
            set_no: repData.setNo,
            form_score: repData.ruleFormScore,
            peak_angle_deg: repData.peakAngleDeg,
            ...(typeof repData.minKneeAngleDeg === 'number'
              ? { min_knee_angle_deg: repData.minKneeAngleDeg }
              : {}),
            target_angle_deg: repData.targetAngleDeg,
            violation_flags: repData.violations.map(v => v.title_en),
            temporal_classification:
              repPred && repPred.success && repPred.prediction
                ? repPred.prediction
                : 'unavailable',
            temporal_model_used: 'BiGRU',
            rehab246_correctness_probability:
              repPred?.correctnessProbability ?? null,
            rehab246_paper_code: r246Mapping.paperAnnotation.paperExerciseCode,
            is_accepted: repData.isAccepted,
            attempt_seq: attemptSeq,
            timestamp_ms: timestampMs,
            working_side: activeFrameWorkingSide,
          });
          appendRepetitionMetric(newMetric);
        } else if (mobiV2RepMapping && (repFramesSnapshot.length >= 6 || mobiphysioV2BufferRef.current.length >= 6)) {
          // Run repetition-level MobiPhysio v2 Correct/Incorrect + EAAQ biomechanical assessment
          const framesForInference =
            repFramesSnapshot.length >= 12
              ? repFramesSnapshot
              : mobiphysioV2BufferRef.current.length >= repFramesSnapshot.length
                ? mobiphysioV2BufferRef.current
                : repFramesSnapshot;
          const repPred = mobiphysioV2Service.predictForAppExerciseFrames({
            appExerciseId: exercise.exercise_id,
            frames: framesForInference,
            minValidFrames: 6,
          });
          if (
            repPred.success &&
            repPred.prediction !== null &&
            repPred.correctnessProbability !== null &&
            repPred.predictedEaaqScore !== null
          ) {
            mobiphysioV2PredictionsHistoryRef.current.push({
              probability: repPred.correctnessProbability,
              prediction: repPred.prediction,
              eaaq_score: repPred.predictedEaaqScore,
              primary_factors_avg_pct: repPred.primaryFactorsAvgPct,
              control_factors_avg_pct: repPred.controlFactorsAvgPct,
              eaaq_subscores: repPred.eaaqSubscores,
              valid_frames: repPred.validFrameCount,
              latency_ms: repPred.latencyMs,
              timestamp_ms: Date.now(),
            });
            setMobiphysioV2State(prev => ({
              ...prev,
              status: 'ready',
              bufferedFrames: framesForInference.length,
              prediction: repPred.prediction,
              correctnessProbability: repPred.correctnessProbability,
              correctnessPercent: repPred.correctnessPercent,
              classificationCutoffEaaq: repPred.classificationCutoffEaaq,
              predictedEaaqScore: repPred.predictedEaaqScore,
              eaaqSubscores: repPred.eaaqSubscores,
              primaryFactorsAvgPct: repPred.primaryFactorsAvgPct,
              controlFactorsAvgPct: repPred.controlFactorsAvgPct,
              lastLatencyMs: repPred.latencyMs,
              lastUpdatedAtMs: Date.now(),
              errorMessage: null,
            }));
          }

          const newMetric: RepetitionMetric = {
            metric_id: `${sessionId}-rep-${repData.repNo}`,
            session_id: sessionId,
            rep_no: repData.repNo,
            set_no: repData.setNo,
            form_score: repData.ruleFormScore,
            peak_angle_deg: repData.peakAngleDeg,
            ...(typeof repData.minKneeAngleDeg === 'number'
              ? { min_knee_angle_deg: repData.minKneeAngleDeg }
              : {}),
            target_angle_deg: repData.targetAngleDeg,
            violation_flags: repData.violations.map(v => v.title_en),
            temporal_classification:
              repPred.success && repPred.prediction
                ? repPred.prediction
                : 'unavailable',
            temporal_model_used: 'BiGRU',
            mobiphysio_v2_correctness_probability:
              repPred.correctnessProbability,
            mobiphysio_v2_eaaq_score: repPred.predictedEaaqScore,
            mobiphysio_v2_paper_code: mobiV2RepMapping.paperExerciseCode,
            timestamp_ms: timestampMs,
            working_side: activeFrameWorkingSide,
          };
          appendRepetitionMetric(newMetric);
        } else {
          // Run separate temporal sequence model classification (FR-02) without combining into rule score
          void temporalModelService
            .classifyRepetitionSequence(repFramesSnapshot)
            .then(temporalRes => {
              setLastTemporalResult(temporalRes);
              const newMetric: RepetitionMetric = {
                metric_id: `${sessionId}-rep-${repData.repNo}`,
                session_id: sessionId,
                rep_no: repData.repNo,
                set_no: repData.setNo,
                form_score: repData.ruleFormScore,
                peak_angle_deg: repData.peakAngleDeg,
                target_angle_deg: repData.targetAngleDeg,
                violation_flags: repData.violations.map(v => v.title_en),
                temporal_classification: temporalRes.predictionAvailable
                  ? temporalRes.isCorrectRepetition
                    ? 'correct'
                    : 'incorrect'
                  : 'unavailable',
                temporal_model_used: temporalRes.modelName,
                timestamp_ms: timestampMs,
                working_side: activeFrameWorkingSide,
              };
              appendRepetitionMetric(newMetric);
            });
        }

        // Advance sequential bilateral workflow (LEFT -> RIGHT -> SET COMPLETE -> NEXT SET LEFT)
        if (
          repData.isAccepted &&
          bilateralWorkflowRef.current.mode === 'SEQUENTIAL_BILATERAL'
        ) {
          const wfRes = recordAcceptedBilateralRepetition(
            bilateralWorkflowRef.current,
            {
              side: bilateralWorkflowRef.current.activeSide,
              formScore: repData.ruleFormScore,
              timestampMs,
            },
          );
          if (wfRes.accepted) {
            bilateralWorkflowRef.current = wfRes.nextState;
            setBilateralWorkflow(wfRes.nextState);
            if (wfRes.announcement) {
              void azureSpeechService.speakCue(
                wfRes.announcement.textEn,
                wfRes.announcement.textUr,
                language,
                timestampMs,
                true,
              );
            }
          }
        }
      }
    },
    [
      activeProtocol,
      coachAdapter,
      continueBilateralTransition,
      exercise,
      isPausedByUser,
      language,
      lockedPersonId,
      mobiphysioV2Service,
      onnxInferenceIntervalMs,
      onnxService,
      poseSource,
      rehab246GraceFrames,
      rehab246Service,
      selectedWorkingSide,
      sessionId,
      setIsPausedByUser,
      stage1Service,
      targetRangeDeg,
      effectiveConfirmed,
      workingSideConfirmed,
      lockedWorkingSide,
    ],
  );

  // Safe target-angle boundary guard:
  // - If the session has not started any repetition yet (REST, 0 accepted, 0 rejected),
  //   adopt updated therapist target angles cleanly.
  // - If a repetition or session is already in progress, NEVER silently mutate active
  //   thresholds mid-repetition; queue the update in `pendingTargetRangeDeg` until the
  //   patient applies it at a safe rest boundary or restarts the exercise.
  useEffect(() => {
    if (
      !Number.isFinite(latestAssignedTargetRangeDeg) ||
      latestAssignedTargetRangeDeg <= 0
    ) {
      return;
    }
    if (Math.abs(latestAssignedTargetRangeDeg - activeTargetRangeDegRef.current) <= 1e-6) {
      setPendingTargetRangeDeg(null);
      return;
    }
    const rs = ruleStateRef.current;
    const isIdleBeforeSession =
      rs.phase === 'REST' && rs.repCount === 0 && (rs.rejectedCount || 0) === 0;
    if (isIdleBeforeSession) {
      activeTargetRangeDegRef.current = latestAssignedTargetRangeDeg;
      setActiveTargetRangeDeg(latestAssignedTargetRangeDeg);
      setPendingTargetRangeDeg(null);
    } else {
      setPendingTargetRangeDeg(latestAssignedTargetRangeDeg);
    }
  }, [latestAssignedTargetRangeDeg]);

  const applyPendingTargetAngleUpdate = useCallback((): boolean => {
    if (pendingTargetRangeDeg === null) {
      return false;
    }
    if (ruleStateRef.current.phase !== 'REST') {
      // Never switch thresholds mid-repetition; wait until patient returns to REST.
      return false;
    }
    activeTargetRangeDegRef.current = pendingTargetRangeDeg;
    setActiveTargetRangeDeg(pendingTargetRangeDeg);
    setPendingTargetRangeDeg(null);
    return true;
  }, [pendingTargetRangeDeg]);

  return {
    currentFrame,
    qualityStatus,
    ruleState,
    repetitionMetrics,
    lastTemporalResult,
    onnxQualityState,
    mobiphysioV2State,
    rehab246State,
    stage1GuardState,
    resetOnnxQualitySequence,
    activeProtocol,
    activeTargetRangeDeg,
    pendingTargetRangeDeg,
    applyPendingTargetAngleUpdate,
    sessionState,
    latestAnalysis,
    latestGuidance,
    discomfortBanner,
    reportDiscomfort,
    markSessionCompleted,
    buildSessionAssessmentReport,
    lockedPersonId,
    trackedPeople,
    focusStatus,
    lockTrack,
    unlockTrack,
    isPausedByUser,
    workingSideLock: workingSideLockRef.current,
    lockedWorkingSide,
    bilateralWorkflow,
    continueBilateralTransition,
    getLatestSessionSnapshot,
    setIsPausedByUser,
    selectPatientByTap,
    ingestCameraPoseCandidates,
  };
}
