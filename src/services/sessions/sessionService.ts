import {
  isSupportedExerciseId,
  SUPPORTED_EXERCISES,
} from '../../constants/exercises';
import {
  ExerciseAssignment,
  ExerciseSessionRecord,
  ExerciseWithAssignment,
  MovementRuleViolation,
  RepetitionMetric,
  SessionAssessmentReport,
  TherapistRecommendation,
} from '../../types';
import { apiClient } from '../api/apiClient';
import {
  computeBilateralSummaryFromMetrics,
  resolveBilateralWorkflowMode,
  resolveTargetRepsPerSide,
} from '../pose/bilateralWorkflow';
import {
  getExerciseLateralityPolicy,
  normalizeLateralitySelection,
} from '../pose/laterality';

export interface CreateSessionPayload {
  assignment_id: string;
  exercise_id: number;
  started_at: string;
  completed_at: string;
  rep_count: number;
  sets_completed: number;
  mean_form_score: number | null;
  post_session_pain: number;
  working_side?: 'left' | 'right' | 'bilateral' | null;
  repetition_metrics: Array<{
    rep_no: number;
    set_no: number;
    form_score: number | null;
    peak_angle_deg: number;
    target_angle_deg: number;
    violation_flags: string[];
    temporal_classification: 'correct' | 'incorrect' | 'unavailable';
    temporal_model_used: string;
    timestamp_ms: number;
    working_side?: 'left' | 'right' | 'bilateral' | null;
  }>;
  detected_violations: MovementRuleViolation[];
  assessment_report?: SessionAssessmentReport;
}

/**
 * Merges the 8 supported clinical exercises with the patient's therapist-controlled
 * assignments. Unassigned exercises remain locked, and obsolete assignments for
 * excluded exercise IDs (4, 8, 11, 12) are safely ignored without crashing.
 */
export function resolveExercisesWithAssignments(
  assignments: ExerciseAssignment[],
): ExerciseWithAssignment[] {
  const supportedAssignments = assignments.filter(a =>
    isSupportedExerciseId(a.exercise_id),
  );
  return SUPPORTED_EXERCISES.map(exercise => {
    const rawMatch =
      supportedAssignments.find(a => a.exercise_id === exercise.exercise_id) ??
      null;
    const policy = getExerciseLateralityPolicy(exercise.exercise_id);
    const isInherentlyBilateral =
      policy.mode === 'bilateral' || policy.forceBilateral;
    const normalizedLaterality = rawMatch
      ? isInherentlyBilateral
        ? 'BILATERAL'
        : normalizeLateralitySelection(
            rawMatch.laterality as unknown as string | null | undefined,
          )
      : null;
    const match = rawMatch
      ? {
          ...rawMatch,
          laterality: normalizedLaterality,
          target_range:
            typeof rawMatch.target_range === 'number' &&
            Number.isFinite(rawMatch.target_range) &&
            rawMatch.target_range > 0
              ? rawMatch.target_range
              : exercise.default_target_range,
        }
      : null;
    const isUnlocked = Boolean(match && match.status === 'unlocked');
    return {
      ...exercise,
      assignment: match,
      isUnlocked,
    };
  });
}

/**
 * Enforces therapist-controlled access (Section 4.B): throws an error if a patient attempts
 * to start an unassigned or locked exercise.
 */
export function assertExerciseUnlockedForPatient(
  exercise: ExerciseWithAssignment,
): void {
  if (!isSupportedExerciseId(exercise.exercise_id)) {
    throw new Error(
      `Exercise "${exercise.name}" (ID ${exercise.exercise_id}) is not supported in RehabIQ.`,
    );
  }
  if (
    !exercise.isUnlocked ||
    !exercise.assignment ||
    exercise.assignment.status !== 'unlocked'
  ) {
    throw new Error(
      `Exercise "${exercise.name}" is locked. Only exercises explicitly assigned by your physiotherapist can be started.`,
    );
  }
}

export class SessionService {
  public async fetchPatientAssignments(): Promise<ExerciseAssignment[]> {
    return apiClient.request<ExerciseAssignment[]>('/patients/me/assignments', {
      method: 'GET',
      headers: {
        'Cache-Control': 'no-cache, no-store',
        Pragma: 'no-cache',
      },
    });
  }

  public async fetchPatientSessions(): Promise<ExerciseSessionRecord[]> {
    return apiClient.request<ExerciseSessionRecord[]>('/sessions', {
      method: 'GET',
    });
  }

  public async fetchApprovedRecommendations(): Promise<TherapistRecommendation[]> {
    return apiClient.request<TherapistRecommendation[]>(
      '/patients/me/recommendations',
      {
        method: 'GET',
      },
    );
  }

  public async submitCompletedSession(
    payload: CreateSessionPayload,
  ): Promise<ExerciseSessionRecord> {
    return apiClient.request<ExerciseSessionRecord>('/sessions', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  public buildLocalSessionSummary(params: {
    sessionId: string;
    exercise: ExerciseWithAssignment;
    startedAt: string;
    completedAt: string;
    setsCompleted: number;
    postSessionPain: number;
    repetitionMetrics: RepetitionMetric[];
    detectedViolations: MovementRuleViolation[];
    assessmentReport?: SessionAssessmentReport;
    workingSide?: 'left' | 'right' | 'bilateral' | null;
  }): ExerciseSessionRecord {
    // Single source of truth: aggregate ONLY accepted repetitions (exclude rejected/incomplete attempts)
    const acceptedMetrics = params.repetitionMetrics.filter(
      m => m.is_accepted !== false,
    );
    // Repetition-weighted overall form score: sum(accepted scores) / count(accepted scored reps)
    const validScores = acceptedMetrics
      .map(m => m.form_score)
      .filter((s): s is number => typeof s === 'number');
    const meanFormScore =
      validScores.length > 0
        ? Math.round(
            (validScores.reduce((acc, v) => acc + v, 0) / validScores.length) *
              10,
          ) / 10
        : null;

    const prescribedSets =
      params.exercise.assignment?.prescribed_sets ?? params.exercise.default_sets ?? 3;
    const prescribedReps =
      params.exercise.assignment?.prescribed_reps ?? params.exercise.default_reps ?? 12;
    const workflowMode = resolveBilateralWorkflowMode({
      exerciseId: params.exercise.exercise_id,
      prescribedLaterality: params.exercise.assignment?.laterality ?? null,
      selectedOption:
        params.workingSide === 'bilateral'
          ? 'both'
          : (params.workingSide ?? null),
    });
    const prescribedRepsPerSide = resolveTargetRepsPerSide({
      exerciseId: params.exercise.exercise_id,
      prescribedReps,
      mode: workflowMode,
    });
    const bilateralSummary = computeBilateralSummaryFromMetrics({
      repetitionMetrics: acceptedMetrics,
      prescribedSets,
      prescribedRepsPerSide,
      workingSide: params.workingSide ?? null,
      setsCompleted: params.setsCompleted,
    });
    const canonicalRepCount = bilateralSummary.is_sequential_bilateral
      ? bilateralSummary.left_reps + bilateralSummary.right_reps
      : acceptedMetrics.length;
    return {
      session_id: params.sessionId,
      assignment_id: params.exercise.assignment?.assignment_id ?? 'unassigned',
      exercise_id: params.exercise.exercise_id,
      exercise_name: params.exercise.name,
      exercise_name_ur: params.exercise.name_ur,
      started_at: params.startedAt,
      completed_at: params.completedAt,
      rep_count: canonicalRepCount,
      sets_completed: bilateralSummary.is_sequential_bilateral
        ? bilateralSummary.completed_sets
        : params.setsCompleted,
      mean_form_score: meanFormScore,
      post_session_pain: params.postSessionPain,
      prescribed_laterality: params.exercise.assignment?.laterality ?? null,
      working_side: params.workingSide ?? null,
      bilateral_summary: bilateralSummary,
      repetition_metrics: acceptedMetrics,
      detected_violations: params.detectedViolations,
      ...(params.assessmentReport
        ? { assessment_report: params.assessmentReport }
        : {}),
    };
  }
}

export const sessionService = new SessionService();
