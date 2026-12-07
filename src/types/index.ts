export type SupportedLanguage = 'en' | 'ur';

export type RehabilitationDomain =
  | 'Shoulder and upper body'
  | 'Hip and lower limb'
  | 'Back and trunk';

export type CameraViewType = 'Frontal' | 'Side' | 'Frontal or slight oblique' | 'Side or front-oblique';

export type Joint17Name =
  | 'nose'
  | 'left_eye'
  | 'right_eye'
  | 'left_ear'
  | 'right_ear'
  | 'left_shoulder'
  | 'right_shoulder'
  | 'left_elbow'
  | 'right_elbow'
  | 'left_wrist'
  | 'right_wrist'
  | 'left_hip'
  | 'right_hip'
  | 'left_knee'
  | 'right_knee'
  | 'left_ankle'
  | 'right_ankle';

export interface Joint17Point {
  index: number;
  name: Joint17Name;
  x: number; // normalized [0, 1]
  y: number; // normalized [0, 1]
  z?: number;
  confidence: number; // [0, 1]
  isMissing: boolean;
  isInterpolated: boolean;
}

export type PoseSourceType = 'MediaPipe' | 'YOLO26n-Pose';

export interface NormalizedPoseFrame {
  timestampMs: number;
  frameIndex: number;
  source: PoseSourceType;
  personId: string;
  joints: Record<Joint17Name, Joint17Point>;
  missingMask: boolean[]; // length 17
}

export interface DetectedPersonCandidate {
  personId: string;
  frameIndex?: number;
  boundingBox: {
    minX: number;
    minY: number;
    maxX: number;
    maxY: number;
  };
  centerX: number;
  centerY: number;
  namedJoints?: Partial<Record<Joint17Name, { x: number; y: number; confidence: number }>>;
  rawLandmarks: Array<{ x: number; y: number; z?: number; visibility?: number; confidence?: number }>;
  source: PoseSourceType;
}

export type TemporalModelName =
  | 'Vanilla RNN'
  | 'LSTM'
  | 'GRU'
  | 'BiLSTM'
  | 'BiGRU'
  | 'TCN';

export interface TemporalInferenceResult {
  modelName: TemporalModelName;
  isModelLoaded: boolean;
  predictionAvailable: boolean;
  isCorrectRepetition: boolean | null;
  confidence: number | null;
  continuousScore?: number | null; // Separate optional experiment only when ground-truth reference exists
  latencyMs: number | null;
  statusMessage: string;
}

export type AssignmentStatus = 'locked' | 'unlocked';
export type PrescribedLaterality = 'LEFT_ONLY' | 'RIGHT_ONLY' | 'BILATERAL';
export type AnatomicalSide = 'left' | 'right' | 'bilateral';

export interface ExerciseDefinition {
  exercise_id: number;
  name: string;
  name_ur: string;
  clinical_alias?: string; // e.g. "Standing hip abduction" in mockup Fig A1/A2 for Leg Abduction
  clinical_alias_ur?: string;
  target_area: RehabilitationDomain;
  typical_context: string;
  candidate_dataset: string;
  capture_view: CameraViewType;
  recommended_camera_setup: string;
  recommended_camera_setup_ur: string;
  required_joints: Joint17Name[];
  default_target_range: number; // degrees
  default_sets: number;
  default_reps: number;
  primary_angle_joints: [Joint17Name, Joint17Name, Joint17Name];
  rest_threshold_deg: number;
  instructions_en: string;
  instructions_ur: string;
}

export interface ExerciseAssignment {
  assignment_id: string;
  patient_id: string;
  exercise_id: number;
  target_range: number; // therapist-defined target angle in degrees
  default_target_angle?: number;
  min_target_angle?: number;
  max_target_angle?: number;
  is_target_customized?: boolean;
  target_angle_updated_at?: string | null;
  prescribed_sets: number;
  prescribed_reps: number;
  status: AssignmentStatus;
  /** Null for legacy assignments that predate laterality prescriptions. */
  laterality?: PrescribedLaterality | null;
  assigned_by_therapist_name?: string;
  updated_at?: string;
}

export interface ExerciseWithAssignment extends ExerciseDefinition {
  assignment: ExerciseAssignment | null;
  isUnlocked: boolean;
}

export type MovementPhase = 'REST' | 'CONCENTRIC' | 'PEAK' | 'ECCENTRIC';

export interface MovementRuleViolation {
  code: string;
  title_en: string;
  title_ur: string;
  cue_en: string;
  cue_ur: string;
  severity: 'Needs focus' | 'Mild';
  set_no: number;
  rep_no: number;
  timestamp_ms: number;
  measured_angle_deg: number;
  target_angle_deg: number;
  affectedJoints?: Joint17Name[];
  affectedBones?: [Joint17Name, Joint17Name][];
}

export interface RepetitionMetric {
  metric_id: string;
  session_id: string;
  rep_no: number;
  set_no: number;
  form_score: number | null;
  peak_angle_deg: number;
  target_angle_deg: number;
  violation_flags: string[];
  temporal_classification: 'correct' | 'incorrect' | 'unavailable';
  temporal_model_used: TemporalModelName;
  rehab246_correctness_probability?: number | null;
  rehab246_paper_code?: 'Ex4' | 'Ex5' | 'Ex6' | null;
  mobiphysio_v2_correctness_probability?: number | null;
  mobiphysio_v2_eaaq_score?: number | null;
  mobiphysio_v2_paper_code?: 'E01' | 'E03' | 'E05' | 'E07' | 'E08' | null;
  is_accepted?: boolean;
  attempt_seq?: number;
  working_side?: AnatomicalSide | null;
  /** Minimum interior bent-knee angle (hip–knee–ankle, in degrees) reached during the repetition (e.g. Forward Lunge ~85°–95°). */
  min_knee_angle_deg?: number | null;
  timestamp_ms: number;
}

export type SharingMode = 'video' | 'report-only';

export interface SharePreference {
  share_id: string;
  session_id: string;
  mode: SharingMode;
  consent_given: boolean;
  video_uri: string | null;
}

export interface BilateralSessionSummary {
  is_sequential_bilateral: boolean;
  left_reps: number;
  right_reps: number;
  left_mean_form_score: number | null;
  right_mean_form_score: number | null;
  completed_sets: number;
  prescribed_sets: number;
  prescribed_reps_per_side: number;
  overall_bilateral_completion_pct: number;
}

export interface SessionReport {
  report_id: string;
  session_id: string;
  summary_metrics: {
    total_reps: number;
    completed_sets: number;
    mean_form_score: number | null;
    correct_reps: number | null;
    incorrect_reps: number | null;
    average_rom_deg: number;
    target_rom_deg: number;
    post_session_pain: number;
    detected_errors_count: number;
    bilateral_summary?: BilateralSessionSummary;
  };
  pose_evidence_uri: string | null;
  generated_at: string;
}

export type LiveSessionState =
  | 'ready'
  | 'calibrating'
  | 'tracking'
  | 'exercise_active'
  | 'insufficient_tracking'
  | 'guidance_required'
  | 'paused'
  | 'completed';

export interface SessionAssessmentReport {
  session_id: string;
  exercise_id: number;
  exercise_name: string;
  is_mobiphysio_model_supported: boolean;
  onnx_exercise_id: 0 | 1 | 2 | 3 | 4 | null;
  is_rehab246_model_supported?: boolean;
  rehab246_paper_exercise_code?: 'Ex4' | 'Ex5' | 'Ex6' | null;
  mobiphysio_paper_exercise_code?: 'E01' | 'E03' | 'E05' | 'E07' | 'E08' | null;
  protocol_version: string | null;
  protocol_approval_status: 'pending' | 'approved' | 'rejected' | 'superseded' | 'not_applicable';
  approving_therapist_id: string | null;
  duration_seconds: number;
  pause_count: number;
  completed_reps: number;
  incomplete_reps: number;
  /** Clearly separated supplementary research-model predictions (NOT a clinically validated outcome). */
  model_assessment: {
    model_name: string;
    is_clinically_validated: false;
    predictions: Array<{ score: number; latency_ms: number | null; timestamp_ms: number }>;
    mean_predicted_score: number | null;
    latest_predicted_score: number | null;
  };
  /** Supplementary REHAB24-6 biomechanical correctness predictions (Ex4, Ex5, Ex6; non-diagnostic). */
  rehab246_assessment?: {
    model_name: string;
    model_version: string;
    paper_exercise_code: 'Ex4' | 'Ex5' | 'Ex6';
    is_clinically_validated: false;
    threshold: number;
    predictions: Array<{
      probability: number;
      prediction: 'correct' | 'incorrect';
      valid_frames: number;
      latency_ms: number | null;
      timestamp_ms: number;
    }>;
    mean_correctness_probability: number | null;
    latest_prediction: 'correct' | 'incorrect' | null;
    correct_count: number;
    incorrect_count: number;
  };
  /** Supplementary MobiPhysio v2 biomechanical Correct/Incorrect classifier + EAAQ 0-100 & 7-item breakdown (E01, E03, E05, E07, E08; non-diagnostic). */
  mobiphysio_v2_assessment?: {
    model_name: string;
    model_version: string;
    paper_exercise_code: 'E01' | 'E03' | 'E05' | 'E07' | 'E08';
    is_clinically_validated: false;
    threshold: number;
    classification_cutoff_eaaq: number;
    predictions: Array<{
      probability: number;
      prediction: 'correct' | 'incorrect';
      eaaq_score: number;
      primary_factors_avg_pct: number | null;
      control_factors_avg_pct: number | null;
      valid_frames: number;
      latency_ms: number | null;
      timestamp_ms: number;
    }>;
    mean_correctness_probability: number | null;
    mean_eaaq_score: number | null;
    latest_prediction: 'correct' | 'incorrect' | null;
    latest_eaaq_score: number | null;
    latest_eaaq_subscores: Record<'PF1' | 'PF2' | 'PF3' | 'PF4' | 'CF1' | 'CF2' | 'CF3', number> | null;
    correct_count: number;
    incorrect_count: number;
  };
  /** Clearly separated deterministic therapist-approved rule observations. */
  rule_observations: {
    approved_rule_violations: Array<{
      rule_id: string;
      rule_name: string;
      severity: string;
      measured_value: number;
      approved_threshold: number | null;
      units: string;
      movement_phase: string;
      requires_therapist_review: boolean;
      timestamp_ms: number;
    }>;
    guidance_delivered: Array<{
      rule_id: string;
      severity: string;
      text_en: string;
      text_ur: string;
      language: SupportedLanguage;
      timestamp_ms: number;
    }>;
  };
  /** Clearly separated pose tracking quality telemetry. */
  tracking_quality: {
    total_frames: number;
    reliable_frames: number;
    insufficient_tracking_frames: number;
    average_confidence: number;
  };
  /** Clearly separated patient-reported symptoms and safety pauses. */
  patient_reported: {
    post_session_pain: number;
    discomfort_reported: boolean;
    discomfort_reports: Array<{ timestamp_ms: number; note?: string }>;
  };
}

export interface ExerciseSessionRecord {
  session_id: string;
  assignment_id: string;
  exercise_id: number;
  exercise_name: string;
  exercise_name_ur: string;
  started_at: string;
  completed_at?: string;
  rep_count: number;
  sets_completed: number;
  mean_form_score: number | null;
  post_session_pain: number;
  prescribed_laterality?: PrescribedLaterality | null;
  working_side?: AnatomicalSide | null;
  bilateral_summary?: BilateralSessionSummary;
  repetition_metrics: RepetitionMetric[];
  detected_violations: MovementRuleViolation[];
  assessment_report?: SessionAssessmentReport;
  therapist_feedback?: string | null;
  share_preference?: SharePreference;
  report?: SessionReport;
}

export interface TherapistInfo {
  therapist_id: string;
  full_name: string;
  organization: string;
  login_email: string;
}

export interface PatientProfile {
  patient_id: string;
  therapist_id: string;
  therapist?: TherapistInfo;
  full_name: string;
  full_name_ur?: string;
  email: string;
  preferred_language: SupportedLanguage;
  age?: number | null;
  gender?: string | null;
  condition?: string | null;
  condition_summary?: string;
  phone_number?: string | null;
  medical_notes?: string | null;
  emergency_contact?: string | null;
  rehabilitation_goals?: string | null;
  created_at?: string | null;
  care_plan_week?: number;
}

export interface TherapistRecommendation {
  recommendation_id: string;
  patient_id: string;
  exercise_id?: number | null;
  exercise_name?: string | null;
  approved_by: string | null;
  therapist_name?: string | null;
  draft_text: string;
  prescribed_sets?: number | null;
  prescribed_reps?: number | null;
  target_range?: number | null;
  progression_note?: string | null;
  rest_seconds?: number | null;
  reviewed_at?: string | null;
  status: 'draft' | 'approved';
  created_at: string;
}

export interface CaptureQualityStatus {
  isReady: boolean;
  framingPassed: boolean;
  distancePassed: boolean;
  lightingPassed: boolean;
  requiredJointsVisible: boolean;
  missingRequiredJoints: Joint17Name[];
  multiplePeopleDetected: boolean;
  patientSelected: boolean;
  selectedPersonId: string | null;
  trackingLost: boolean;
  prolongedGapDetected: boolean;
  guidanceMessageEn: string;
  guidanceMessageUr: string;
}

export interface RAGCitation {
  source_id: string;
  label_en: string;
  label_ur: string;
  section?: string;
}

export interface CoachChatMessage {
  id: string;
  sender: 'patient' | 'coach';
  text_en: string;
  text_ur: string;
  timestamp: string;
  citations?: RAGCitation[];
  quick_actions?: Array<{
    id: string;
    label_en: string;
    label_ur: string;
    action_type: 'show_exercise_guide' | 'message_therapist' | 'ask_followup';
  }>;
}

export interface AppNotification {
  notification_id: string;
  recipient_role: 'patient' | 'therapist';
  recipient_id: string;
  category: 'assignment' | 'session' | 'report' | 'progress' | 'recommendation';
  title: string;
  message: string;
  related_entity_id?: string | null;
  is_read: boolean;
  created_at: string;
}
