import { enStrings } from '../../localization/en/strings';
import { urStrings } from '../../localization/ur/strings';
import {
  AnatomicalSide,
  BilateralSessionSummary,
  PrescribedLaterality,
  RepetitionMetric,
  SupportedLanguage,
} from '../../types';
import {
  getExerciseLateralityPolicy,
  getExerciseLimbCategory,
  normalizeLateralitySelection,
} from './laterality';

/**
 * Execution mode for a session:
 * - LEFT_ONLY: single anatomical left side across all prescribed sets.
 * - RIGHT_ONLY: single anatomical right side across all prescribed sets.
 * - SEQUENTIAL_BILATERAL: user/therapist chose BOTH on a single-limb / shoulder exercise;
 *   every set strictly executes LEFT (targetReps) -> transition -> RIGHT (targetReps) -> set complete.
 * - SIMULTANEOUS_BILATERAL: inherently bilateral exercises (Squat, Lumbar Flexion, Trunk).
 */
export type BilateralWorkflowMode =
  | 'LEFT_ONLY'
  | 'RIGHT_ONLY'
  | 'SEQUENTIAL_BILATERAL'
  | 'SIMULTANEOUS_BILATERAL';

export type BilateralWorkflowPhase =
  | 'ACTIVE_LEFT'
  | 'TRANSITION_TO_RIGHT'
  | 'ACTIVE_RIGHT'
  | 'SET_COMPLETE_TRANSITION'
  | 'ACTIVE_BILATERAL'
  | 'SESSION_COMPLETE';

export interface BilateralCoachAnnouncement {
  event:
    | 'SESSION_START'
    | 'LEFT_COMPLETE_SWITCH_RIGHT'
    | 'RIGHT_COMPLETE_SET_DONE'
    | 'NEXT_SET_START_LEFT'
    | 'SESSION_COMPLETE'
    | 'CONTROLLED_MOVEMENT';
  textEn: string;
  textUr: string;
}

export interface BilateralWorkflowState {
  exerciseId: number;
  limbCategory: 'arm' | 'leg';
  mode: BilateralWorkflowMode;
  prescribedLaterality: PrescribedLaterality | null;
  totalSets: number;
  targetRepsPerSide: number;
  currentSet: number;
  /** Currently locked anatomical side for pose tracking and rule evaluation. */
  activeSide: AnatomicalSide;
  phase: BilateralWorkflowPhase;
  /** Repetitions completed in the CURRENT set for each side. */
  currentSetLeftReps: number;
  currentSetRightReps: number;
  /** Cumulative accepted repetitions across all sets for each side. */
  totalLeftReps: number;
  totalRightReps: number;
  /** Independent per-side form score histories (0-100). */
  leftFormScores: number[];
  rightFormScores: number[];
  /** Number of fully completed sets (for SEQUENTIAL_BILATERAL, BOTH left & right finished). */
  completedSets: number;
  /** Timestamp until which new reps are ignored to prevent accidental duplicate counts during side transition. */
  transitionCooldownUntilMs: number;
  /** True while paused for user pause or active-side occlusion (preserves all progress & side lock). */
  isPaused: boolean;
  pauseReason: 'USER_PAUSE' | 'OCCLUSION' | 'SIDE_TRANSITION' | null;
  /** Latest bilingual announcement emitted by the workflow. */
  lastAnnouncement: BilateralCoachAnnouncement | null;
}

export const DEFAULT_SIDE_TRANSITION_COOLDOWN_MS = 2500;

function formatTemplate(template: string, setNo: number): string {
  return template.replace('{set}', String(setNo));
}

export function resolveBilateralWorkflowMode(params: {
  exerciseId: number;
  prescribedLaterality?: PrescribedLaterality | string | null;
  selectedOption: 'left' | 'right' | 'both' | 'bilateral' | null;
}): BilateralWorkflowMode {
  const policy = getExerciseLateralityPolicy(params.exerciseId);
  if (policy.mode === 'bilateral' || policy.forceBilateral) {
    return 'SIMULTANEOUS_BILATERAL';
  }
  const normalizedPrescribed = normalizeLateralitySelection(
    params.prescribedLaterality,
  );
  // Therapist-prescribed laterality is the authoritative source of truth and
  // cannot be overridden by any client-side selectedOption.
  if (normalizedPrescribed === 'LEFT_ONLY') {
    return 'LEFT_ONLY';
  }
  if (normalizedPrescribed === 'RIGHT_ONLY') {
    return 'RIGHT_ONLY';
  }
  if (normalizedPrescribed === 'BILATERAL') {
    return 'SEQUENTIAL_BILATERAL';
  }
  if (params.selectedOption === 'left') {
    return 'LEFT_ONLY';
  }
  if (params.selectedOption === 'right') {
    return 'RIGHT_ONLY';
  }
  if (params.selectedOption === 'both' || params.selectedOption === 'bilateral') {
    return 'SEQUENTIAL_BILATERAL';
  }
  return 'LEFT_ONLY';
}

export function buildStartAnnouncement(
  mode: BilateralWorkflowMode,
  limbCategory: 'arm' | 'leg',
): BilateralCoachAnnouncement {
  const isArm = limbCategory === 'arm';
  if (mode === 'SEQUENTIAL_BILATERAL' || mode === 'LEFT_ONLY') {
    return {
      event: 'SESSION_START',
      textEn: isArm
        ? enStrings.bilateral.coachStartLeftArm
        : enStrings.bilateral.coachStartLeftLeg,
      textUr: isArm
        ? urStrings.bilateral.coachStartLeftArm
        : urStrings.bilateral.coachStartLeftLeg,
    };
  }
  if (mode === 'RIGHT_ONLY') {
    return {
      event: 'SESSION_START',
      textEn: isArm
        ? enStrings.bilateral.coachRightOnlyStartArm
        : enStrings.bilateral.coachRightOnlyStartLeg,
      textUr: isArm
        ? urStrings.bilateral.coachRightOnlyStartArm
        : urStrings.bilateral.coachRightOnlyStartLeg,
    };
  }
  return {
    event: 'CONTROLLED_MOVEMENT',
    textEn: enStrings.bilateral.coachControlledMovement,
    textUr: urStrings.bilateral.coachControlledMovement,
  };
}

/**
 * Resolves per-side target repetitions for an exercise prescription.
 * For Forward Lunge (#9) when BOTH legs are prescribed (SEQUENTIAL_BILATERAL),
 * prescribed repetitions are divided equally between LEFT and RIGHT legs
 * (e.g. 10 prescribed -> 5 LEFT completed first, then 5 RIGHT).
 */
export function resolveTargetRepsPerSide(params: {
  exerciseId: number;
  prescribedReps: number;
  mode: BilateralWorkflowMode;
}): number {
  const safePrescribed = Math.max(1, Math.round(params.prescribedReps));
  if (params.exerciseId === 9 && params.mode === 'SEQUENTIAL_BILATERAL') {
    return Math.max(1, Math.floor(safePrescribed / 2));
  }
  return safePrescribed;
}

export function createInitialBilateralWorkflowState(params: {
  exerciseId: number;
  prescribedLaterality?: PrescribedLaterality | null;
  selectedOption: 'left' | 'right' | 'both' | 'bilateral' | null;
  totalSets: number;
  targetRepsPerSide?: number;
  prescribedReps?: number;
}): BilateralWorkflowState {
  const mode = resolveBilateralWorkflowMode(params);
  const limbCategory = getExerciseLimbCategory(params.exerciseId);
  const safeSets = Math.max(1, Math.round(params.totalSets));
  const safeReps =
    typeof params.prescribedReps === 'number'
      ? resolveTargetRepsPerSide({
          exerciseId: params.exerciseId,
          prescribedReps: params.prescribedReps,
          mode,
        })
      : Math.max(1, Math.round(params.targetRepsPerSide ?? 12));

  let activeSide: AnatomicalSide = 'bilateral';
  let phase: BilateralWorkflowPhase = 'ACTIVE_BILATERAL';
  if (mode === 'SEQUENTIAL_BILATERAL' || mode === 'LEFT_ONLY') {
    activeSide = 'left';
    phase = 'ACTIVE_LEFT';
  } else if (mode === 'RIGHT_ONLY') {
    activeSide = 'right';
    phase = 'ACTIVE_RIGHT';
  }

  return {
    exerciseId: params.exerciseId,
    limbCategory,
    mode,
    prescribedLaterality: params.prescribedLaterality ?? null,
    totalSets: safeSets,
    targetRepsPerSide: safeReps,
    currentSet: 1,
    activeSide,
    phase,
    currentSetLeftReps: 0,
    currentSetRightReps: 0,
    totalLeftReps: 0,
    totalRightReps: 0,
    leftFormScores: [],
    rightFormScores: [],
    completedSets: 0,
    transitionCooldownUntilMs: 0,
    isPaused: false,
    pauseReason: null,
    lastAnnouncement: buildStartAnnouncement(mode, limbCategory),
  };
}

export interface BilateralRepRecordResult {
  nextState: BilateralWorkflowState;
  accepted: boolean;
  ignoredReason?: 'PAUSED' | 'TRANSITION_COOLDOWN' | 'WRONG_SIDE' | 'SESSION_COMPLETE';
  sideTransitionTriggered: boolean;
  setCompletedTriggered: boolean;
  sessionCompletedTriggered: boolean;
  announcement: BilateralCoachAnnouncement | null;
}

/**
 * Records one accepted repetition against the bilateral workflow.
 * Enforces:
 * - Strict anatomical side lock (rejects opposite-side reps).
 * - Transition cooldown guard (prevents duplicate reps during side switch).
 * - Exact per-set LEFT -> RIGHT -> SET COMPLETE -> NEXT SET LEFT progression.
 * - Independent left/right counters and form score histories.
 */
export function recordAcceptedBilateralRepetition(
  state: BilateralWorkflowState,
  params: {
    side: AnatomicalSide;
    formScore: number | null;
    timestampMs: number;
    transitionCooldownMs?: number;
  },
): BilateralRepRecordResult {
  const cooldownMs =
    params.transitionCooldownMs ?? DEFAULT_SIDE_TRANSITION_COOLDOWN_MS;

  if (state.phase === 'SESSION_COMPLETE') {
    return {
      nextState: state,
      accepted: false,
      ignoredReason: 'SESSION_COMPLETE',
      sideTransitionTriggered: false,
      setCompletedTriggered: false,
      sessionCompletedTriggered: false,
      announcement: null,
    };
  }

  if (
    state.isPaused ||
    state.phase === 'TRANSITION_TO_RIGHT' ||
    state.phase === 'SET_COMPLETE_TRANSITION'
  ) {
    return {
      nextState: state,
      accepted: false,
      ignoredReason:
        state.pauseReason === 'SIDE_TRANSITION' ? 'TRANSITION_COOLDOWN' : 'PAUSED',
      sideTransitionTriggered: false,
      setCompletedTriggered: false,
      sessionCompletedTriggered: false,
      announcement: null,
    };
  }

  if (params.timestampMs < state.transitionCooldownUntilMs) {
    return {
      nextState: state,
      accepted: false,
      ignoredReason: 'TRANSITION_COOLDOWN',
      sideTransitionTriggered: false,
      setCompletedTriggered: false,
      sessionCompletedTriggered: false,
      announcement: null,
    };
  }

  if (params.side !== state.activeSide) {
    return {
      nextState: state,
      accepted: false,
      ignoredReason: 'WRONG_SIDE',
      sideTransitionTriggered: false,
      setCompletedTriggered: false,
      sessionCompletedTriggered: false,
      announcement: null,
    };
  }

  const isArm = state.limbCategory === 'arm';
  const nextLeftScores =
    params.side === 'left' && typeof params.formScore === 'number'
      ? [...state.leftFormScores, params.formScore]
      : state.leftFormScores;
  const nextRightScores =
    params.side === 'right' && typeof params.formScore === 'number'
      ? [...state.rightFormScores, params.formScore]
      : state.rightFormScores;

  // -------------------------------------------------------------------------
  // SEQUENTIAL BILATERAL MODE: LEFT -> RIGHT -> SET COMPLETE -> NEXT SET LEFT
  // -------------------------------------------------------------------------
  if (state.mode === 'SEQUENTIAL_BILATERAL') {
    if (state.phase === 'ACTIVE_LEFT') {
      const nextSetLeft = state.currentSetLeftReps + 1;
      const nextTotalLeft = state.totalLeftReps + 1;

      if (nextSetLeft >= state.targetRepsPerSide) {
        const announcement: BilateralCoachAnnouncement = {
          event: 'LEFT_COMPLETE_SWITCH_RIGHT',
          textEn: isArm
            ? enStrings.bilateral.coachLeftCompleteSwitchRightArm
            : enStrings.bilateral.coachLeftCompleteSwitchRightLeg,
          textUr: isArm
            ? urStrings.bilateral.coachLeftCompleteSwitchRightArm
            : urStrings.bilateral.coachLeftCompleteSwitchRightLeg,
        };
        return {
          nextState: {
            ...state,
            currentSetLeftReps: nextSetLeft,
            totalLeftReps: nextTotalLeft,
            leftFormScores: nextLeftScores,
            phase: 'TRANSITION_TO_RIGHT',
            isPaused: true,
            pauseReason: 'SIDE_TRANSITION',
            transitionCooldownUntilMs: params.timestampMs + cooldownMs,
            lastAnnouncement: announcement,
          },
          accepted: true,
          sideTransitionTriggered: true,
          setCompletedTriggered: false,
          sessionCompletedTriggered: false,
          announcement,
        };
      }

      return {
        nextState: {
          ...state,
          currentSetLeftReps: nextSetLeft,
          totalLeftReps: nextTotalLeft,
          leftFormScores: nextLeftScores,
        },
        accepted: true,
        sideTransitionTriggered: false,
        setCompletedTriggered: false,
        sessionCompletedTriggered: false,
        announcement: null,
      };
    }

    if (state.phase === 'ACTIVE_RIGHT') {
      const nextSetRight = state.currentSetRightReps + 1;
      const nextTotalRight = state.totalRightReps + 1;

      if (nextSetRight >= state.targetRepsPerSide) {
        const nextCompletedSets = state.completedSets + 1;
        const isFinalSet = nextCompletedSets >= state.totalSets;

        if (isFinalSet) {
          const setDoneEn = formatTemplate(
            enStrings.bilateral.coachRightCompleteSetDone,
            state.currentSet,
          );
          const setDoneUr = formatTemplate(
            urStrings.bilateral.coachRightCompleteSetDone,
            state.currentSet,
          );
          const announcement: BilateralCoachAnnouncement = {
            event: 'SESSION_COMPLETE',
            textEn: `${setDoneEn} ${enStrings.bilateral.coachAllSetsComplete}`,
            textUr: `${setDoneUr} ${urStrings.bilateral.coachAllSetsComplete}`,
          };
          return {
            nextState: {
              ...state,
              currentSetRightReps: nextSetRight,
              totalRightReps: nextTotalRight,
              rightFormScores: nextRightScores,
              completedSets: nextCompletedSets,
              phase: 'SESSION_COMPLETE',
              isPaused: true,
              pauseReason: null,
              transitionCooldownUntilMs: params.timestampMs + cooldownMs,
              lastAnnouncement: announcement,
            },
            accepted: true,
            sideTransitionTriggered: false,
            setCompletedTriggered: true,
            sessionCompletedTriggered: true,
            announcement,
          };
        }

        const nextSetNumber = state.currentSet + 1;
        const setDoneEn = formatTemplate(
          enStrings.bilateral.coachRightCompleteSetDone,
          state.currentSet,
        );
        const setDoneUr = formatTemplate(
          urStrings.bilateral.coachRightCompleteSetDone,
          state.currentSet,
        );
        const nextSetEn = formatTemplate(
          isArm
            ? enStrings.bilateral.coachBeginNextSetLeftArm
            : enStrings.bilateral.coachBeginNextSetLeftLeg,
          nextSetNumber,
        );
        const nextSetUr = formatTemplate(
          isArm
            ? urStrings.bilateral.coachBeginNextSetLeftArm
            : urStrings.bilateral.coachBeginNextSetLeftLeg,
          nextSetNumber,
        );
        const announcement: BilateralCoachAnnouncement = {
          event: 'RIGHT_COMPLETE_SET_DONE',
          textEn: `${setDoneEn} ${nextSetEn}`,
          textUr: `${setDoneUr} ${nextSetUr}`,
        };

        return {
          nextState: {
            ...state,
            currentSetRightReps: nextSetRight,
            totalRightReps: nextTotalRight,
            rightFormScores: nextRightScores,
            completedSets: nextCompletedSets,
            phase: 'SET_COMPLETE_TRANSITION',
            isPaused: true,
            pauseReason: 'SIDE_TRANSITION',
            transitionCooldownUntilMs: params.timestampMs + cooldownMs,
            lastAnnouncement: announcement,
          },
          accepted: true,
          sideTransitionTriggered: true,
          setCompletedTriggered: true,
          sessionCompletedTriggered: false,
          announcement,
        };
      }

      return {
        nextState: {
          ...state,
          currentSetRightReps: nextSetRight,
          totalRightReps: nextTotalRight,
          rightFormScores: nextRightScores,
        },
        accepted: true,
        sideTransitionTriggered: false,
        setCompletedTriggered: false,
        sessionCompletedTriggered: false,
        announcement: null,
      };
    }
  }

  // -------------------------------------------------------------------------
  // SINGLE-SIDE (LEFT_ONLY / RIGHT_ONLY) OR SIMULTANEOUS BILATERAL MODE
  // -------------------------------------------------------------------------
  const nextSetLeft =
    params.side === 'left' ? state.currentSetLeftReps + 1 : state.currentSetLeftReps;
  const nextSetRight =
    params.side === 'right' ? state.currentSetRightReps + 1 : state.currentSetRightReps;
  const nextTotalLeft =
    params.side === 'left' ? state.totalLeftReps + 1 : state.totalLeftReps;
  const nextTotalRight =
    params.side === 'right' ? state.totalRightReps + 1 : state.totalRightReps;

  const activeSetReps =
    params.side === 'left'
      ? nextSetLeft
      : params.side === 'right'
        ? nextSetRight
        : state.currentSetLeftReps + 1;

  if (activeSetReps >= state.targetRepsPerSide) {
    const nextCompletedSets = state.completedSets + 1;
    const isFinalSet = nextCompletedSets >= state.totalSets;
    return {
      nextState: {
        ...state,
        currentSetLeftReps: isFinalSet ? nextSetLeft : 0,
        currentSetRightReps: isFinalSet ? nextSetRight : 0,
        totalLeftReps: nextTotalLeft,
        totalRightReps: nextTotalRight,
        leftFormScores: nextLeftScores,
        rightFormScores: nextRightScores,
        completedSets: nextCompletedSets,
        currentSet: isFinalSet ? state.currentSet : state.currentSet + 1,
        phase: isFinalSet ? 'SESSION_COMPLETE' : state.phase,
        isPaused: isFinalSet,
        pauseReason: null,
      },
      accepted: true,
      sideTransitionTriggered: false,
      setCompletedTriggered: true,
      sessionCompletedTriggered: isFinalSet,
      announcement: null,
    };
  }

  return {
    nextState: {
      ...state,
      currentSetLeftReps:
        params.side === 'bilateral' ? activeSetReps : nextSetLeft,
      currentSetRightReps: nextSetRight,
      totalLeftReps: nextTotalLeft,
      totalRightReps: nextTotalRight,
      leftFormScores: nextLeftScores,
      rightFormScores: nextRightScores,
    },
    accepted: true,
    sideTransitionTriggered: false,
    setCompletedTriggered: false,
    sessionCompletedTriggered: false,
    announcement: null,
  };
}

/**
 * Completes a side or set transition and activates the next anatomical side block:
 * - TRANSITION_TO_RIGHT -> ACTIVE_RIGHT (activeSide = 'right')
 * - SET_COMPLETE_TRANSITION -> ACTIVE_LEFT on currentSet + 1 (activeSide = 'left', currentSet counters reset to 0)
 */
export function advanceBilateralTransition(
  state: BilateralWorkflowState,
  _nowMs?: number,
): BilateralWorkflowState {
  if (state.phase === 'TRANSITION_TO_RIGHT') {
    return {
      ...state,
      activeSide: 'right',
      phase: 'ACTIVE_RIGHT',
      isPaused: false,
      pauseReason: null,
      transitionCooldownUntilMs: 0,
    };
  }
  if (state.phase === 'SET_COMPLETE_TRANSITION') {
    return {
      ...state,
      currentSet: Math.min(state.totalSets, state.currentSet + 1),
      activeSide: 'left',
      phase: 'ACTIVE_LEFT',
      currentSetLeftReps: 0,
      currentSetRightReps: 0,
      isPaused: false,
      pauseReason: null,
      transitionCooldownUntilMs: 0,
    };
  }
  return state;
}

/**
 * Pauses tracking due to user pause or active-side occlusion.
 * Preserves all completed reps, form scores, and the locked anatomical side.
 */
export function pauseBilateralWorkflow(
  state: BilateralWorkflowState,
  reason: 'USER_PAUSE' | 'OCCLUSION',
): BilateralWorkflowState {
  if (state.phase === 'SESSION_COMPLETE') {
    return state;
  }
  return {
    ...state,
    isPaused: true,
    pauseReason: reason,
  };
}

/**
 * Resumes tracking on the EXACT same locked anatomical side without resetting progress.
 */
export function resumeBilateralWorkflow(
  state: BilateralWorkflowState,
): BilateralWorkflowState {
  if (
    state.phase === 'SESSION_COMPLETE' ||
    state.phase === 'TRANSITION_TO_RIGHT' ||
    state.phase === 'SET_COMPLETE_TRANSITION'
  ) {
    return state;
  }
  return {
    ...state,
    isPaused: false,
    pauseReason: null,
  };
}

export function getBilateralAnnouncementText(
  announcement: BilateralCoachAnnouncement,
  language: SupportedLanguage,
): string {
  return language === 'ur' ? announcement.textUr : announcement.textEn;
}

function meanScore(scores: readonly number[]): number | null {
  if (scores.length === 0) return null;
  const sum = scores.reduce((acc, v) => acc + v, 0);
  return Math.round((sum / scores.length) * 10) / 10;
}

export function computeBilateralSummaryFromWorkflow(
  state: BilateralWorkflowState,
): BilateralSessionSummary {
  const isSeq = state.mode === 'SEQUENTIAL_BILATERAL';
  const totalTarget = isSeq
    ? Math.max(1, state.totalSets * state.targetRepsPerSide * 2)
    : Math.max(1, state.totalSets * state.targetRepsPerSide);
  const completedTotal = isSeq
    ? state.totalLeftReps + state.totalRightReps
    : Math.max(state.totalLeftReps, state.totalRightReps);
  return {
    is_sequential_bilateral: isSeq,
    left_reps: state.totalLeftReps,
    right_reps: state.totalRightReps,
    left_mean_form_score: meanScore(state.leftFormScores),
    right_mean_form_score: meanScore(state.rightFormScores),
    completed_sets: state.completedSets,
    prescribed_sets: state.totalSets,
    prescribed_reps_per_side: state.targetRepsPerSide,
    overall_bilateral_completion_pct: Math.min(
      100,
      Math.round((completedTotal / totalTarget) * 100),
    ),
  };
}

export function computeBilateralSummaryFromMetrics(params: {
  repetitionMetrics: readonly RepetitionMetric[];
  prescribedSets: number;
  prescribedRepsPerSide: number;
  workingSide?: AnatomicalSide | null;
  setsCompleted: number;
}): BilateralSessionSummary {
  const accepted = params.repetitionMetrics.filter(m => m.is_accepted !== false);
  const leftMetrics = accepted.filter(m => m.working_side === 'left');
  const rightMetrics = accepted.filter(m => m.working_side === 'right');

  const leftScores = leftMetrics
    .map(m => m.form_score)
    .filter((s): s is number => typeof s === 'number');
  const rightScores = rightMetrics
    .map(m => m.form_score)
    .filter((s): s is number => typeof s === 'number');

  const isSeq =
    (params.workingSide === 'bilateral' &&
      (leftMetrics.length > 0 || rightMetrics.length > 0)) ||
    (leftMetrics.length > 0 && rightMetrics.length > 0);

  let completedSets = params.setsCompleted;
  if (isSeq) {
    const leftBySet = new Map<number, number>();
    const rightBySet = new Map<number, number>();
    for (const m of leftMetrics) {
      leftBySet.set(m.set_no, (leftBySet.get(m.set_no) ?? 0) + 1);
    }
    for (const m of rightMetrics) {
      rightBySet.set(m.set_no, (rightBySet.get(m.set_no) ?? 0) + 1);
    }
    const allSets = new Set([...leftBySet.keys(), ...rightBySet.keys()]);
    completedSets = 0;
    for (const setNo of allSets) {
      if (
        (leftBySet.get(setNo) ?? 0) >= params.prescribedRepsPerSide &&
        (rightBySet.get(setNo) ?? 0) >= params.prescribedRepsPerSide
      ) {
        completedSets += 1;
      }
    }
  }

  const totalTarget = isSeq
    ? Math.max(1, params.prescribedSets * params.prescribedRepsPerSide * 2)
    : Math.max(1, params.prescribedSets * params.prescribedRepsPerSide);
  const doneCount = isSeq
    ? leftMetrics.length + rightMetrics.length
    : accepted.length;

  return {
    is_sequential_bilateral: isSeq,
    left_reps: leftMetrics.length,
    right_reps: rightMetrics.length,
    left_mean_form_score: meanScore(leftScores),
    right_mean_form_score: meanScore(rightScores),
    completed_sets: completedSets,
    prescribed_sets: params.prescribedSets,
    prescribed_reps_per_side: params.prescribedRepsPerSide,
    overall_bilateral_completion_pct: Math.min(
      100,
      Math.round((doneCount / totalTarget) * 100),
    ),
  };
}
