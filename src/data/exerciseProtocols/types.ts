import { Joint17Name } from '../../types';
import { MobiPhysioExerciseKey } from '../../services/ai/mobiphysioModelConfig';
import {
  Rehab246ExerciseKey,
  Rehab246PaperAnnotation,
  Rehab246PaperExerciseCode,
} from '../../services/ai/rehab246ModelConfig';

export type SupportedProtocolExerciseKey =
  | MobiPhysioExerciseKey
  | Rehab246ExerciseKey;

export type ProtocolDatasetSource = 'MobiPhysio' | 'REHAB24-6';

export type ProtocolApprovalStatus =
  | 'pending'
  | 'approved'
  | 'rejected'
  | 'superseded';

export type ProtocolRuleSeverity =
  | 'info'
  | 'mild'
  | 'moderate'
  | 'stop_session';

export type ProtocolRuleOperator =
  | 'gt'
  | 'gte'
  | 'lt'
  | 'lte'
  | 'outside_range';

export type ProtocolMeasurementKey =
  | 'hip_flexion_angle_deg'
  | 'knee_flexion_angle_deg'
  | 'lumbar_flexion_angle_deg'
  | 'shoulder_abduction_angle_deg'
  | 'elbow_extension_angle_deg'
  | 'shoulder_hiking_tilt_deg'
  | 'ear_shoulder_gap_norm'
  | 'circumduction_radius_norm'
  | 'circumduction_circularity_ratio'
  | 'external_rotation_angle_deg'
  | 'elbow_flexion_angle_deg'
  | 'elbow_trunk_drift_norm'
  | 'trunk_inclination_deg'
  | 'left_right_asymmetry_deg'
  | 'angular_velocity_deg_per_sec'
  | 'movement_smoothness'
  // REHAB24-6 biomechanical measurements (Ex4 Leg Abduction, Ex5 Forward Lunge, Ex6 Squat)
  | 'leg_abduction_angle_deg'
  | 'pelvic_tilt_deg'
  | 'inter_leg_angle_deg'
  | 'squat_depth_knee_angle_deg'
  | 'knee_valgus_offset_norm'
  | 'front_knee_angle_deg'
  | 'selected_knee_angle_deg'
  | 'min_knee_angle_deg'
  | 'knee_flexion_excursion_deg'
  | 'back_knee_angle_deg'
  | 'stride_length_norm'
  | 'knee_over_toe_offset_norm';

export interface ProtocolMovementPhaseDefinition {
  phase_id: string;
  label_en: string;
  label_ur: string;
  cue_en: string;
  cue_ur: string;
}

export interface ProtocolCompensatoryMovement {
  code: string;
  description_en: string;
  description_ur: string;
}

export interface ProtocolStopCondition {
  code: string;
  description_en: string;
  description_ur: string;
  requires_therapist_approval: boolean;
  approval_status: ProtocolApprovalStatus;
}

export interface ProtocolMovementParameters {
  /** Therapist-approved target ROM angle in degrees (null until therapist-approved). */
  target_range_deg: number | null;
  /** Minimum ROM excursion required to count a valid repetition (null until therapist-approved). */
  min_valid_rep_range_deg: number | null;
  /** Resting posture angle threshold in degrees (null until therapist-approved). */
  rest_angle_deg: number | null;
  /** Maximum permitted movement speed in deg/s (null until therapist-approved). */
  max_safe_speed_deg_per_sec: number | null;
  /** Minimum landmark tracking confidence required for reliable measurement (null -> default capture quality gate). */
  min_landmark_confidence: number | null;
  requires_therapist_approval: boolean;
  approval_status: ProtocolApprovalStatus;
}

export interface ExerciseProtocolRule {
  rule_id: string;
  exercise_id: number;
  onnx_exercise_id: 0 | 1 | 2 | 3 | 4 | null;
  rehab246_paper_code?: Rehab246PaperExerciseCode;
  name: string;
  condition_description: string;
  required_measurement: ProtocolMeasurementKey;
  operator: ProtocolRuleOperator;
  /** Clinical threshold value. MUST remain null until explicitly supplied & approved by a physiotherapist. */
  approved_threshold: number | null;
  approved_min?: number | null;
  approved_max?: number | null;
  units: string;
  /** Severity defined by approving physiotherapist (null until approved). */
  severity: ProtocolRuleSeverity | null;
  correction_en: string;
  correction_ur: string;
  cooldown_ms: number;
  requires_session_pause: boolean;
  requires_therapist_review: boolean;
  affected_joints: Joint17Name[];
  affected_bones: Array<[Joint17Name, Joint17Name]>;
  requires_therapist_approval: boolean;
  approval_status: ProtocolApprovalStatus;
  approving_therapist_id: string | null;
  approved_at: string | null;
  missing_clinical_inputs: string[];
}

export interface ExerciseProtocol {
  protocol_id: string;
  exercise_id: number;
  onnx_exercise_id: 0 | 1 | 2 | 3 | 4 | null;
  dataset_source?: ProtocolDatasetSource;
  rehab246_paper_code?: Rehab246PaperExerciseCode;
  paper_annotation?: Rehab246PaperAnnotation;
  exercise_key: SupportedProtocolExerciseKey;
  exercise_name_en: string;
  exercise_name_ur: string;
  therapist_approved_purpose_en: string | null;
  therapist_approved_purpose_ur: string | null;
  starting_position_en: string;
  starting_position_ur: string;
  preparation_instructions_en: string[];
  preparation_instructions_ur: string[];
  movement_instructions_en: string[];
  movement_instructions_ur: string[];
  movement_phases: ProtocolMovementPhaseDefinition[];
  relevant_joints: Joint17Name[];
  required_tracking_joints: Joint17Name[];
  approved_movement_parameters: ProtocolMovementParameters;
  common_compensatory_movements: ProtocolCompensatoryMovement[];
  error_detection_rules: ExerciseProtocolRule[];
  /** Breathing instructions remain null unless explicitly approved by a physiotherapist. */
  breathing_instructions_en: string | null;
  breathing_instructions_ur: string | null;
  safety_precautions_en: string[];
  safety_precautions_ur: string[];
  stop_conditions: ProtocolStopCondition[];
  /** Easier variation / regression remains null unless explicitly approved by a physiotherapist. */
  easier_variation_en: string | null;
  easier_variation_ur: string | null;
  protocol_version: string;
  requires_therapist_approval: boolean;
  approval_status: ProtocolApprovalStatus;
  approving_therapist_id: string | null;
  approving_therapist_name: string | null;
  approved_at: string | null;
  source_attribution: string;
  pending_approval_items: string[];
}

export interface TherapistRuleApprovalInput {
  rule_id: string;
  approved_threshold: number | null;
  approved_min?: number | null;
  approved_max?: number | null;
  severity: ProtocolRuleSeverity;
  correction_en?: string;
  correction_ur?: string;
  cooldown_ms?: number;
  requires_session_pause?: boolean;
  requires_therapist_review?: boolean;
}

export interface TherapistProtocolApprovalPayload {
  actor_role: 'therapist' | 'patient';
  therapist_id: string;
  therapist_name: string;
  protocol_version: string;
  approved_at?: string;
  therapist_approved_purpose_en?: string;
  therapist_approved_purpose_ur?: string;
  breathing_instructions_en?: string | null;
  breathing_instructions_ur?: string | null;
  easier_variation_en?: string | null;
  easier_variation_ur?: string | null;
  approved_movement_parameters?: Partial<
    Omit<ProtocolMovementParameters, 'requires_therapist_approval' | 'approval_status'>
  >;
  approved_rules: TherapistRuleApprovalInput[];
}
