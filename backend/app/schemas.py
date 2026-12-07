"""Pydantic schemas for RehabIQ FastAPI backend."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, validator


class LoginRequestSchema(BaseModel):
    email: str
    password: str


class TherapistOutSchema(BaseModel):
    therapist_id: str
    full_name: str
    organization: str
    login_email: str


class PatientOutSchema(BaseModel):
    patient_id: str
    therapist_id: str
    therapist: Optional[TherapistOutSchema] = None
    full_name: str
    full_name_ur: Optional[str] = None
    email: str
    preferred_language: Literal["en", "ur"]
    age: Optional[int] = None
    gender: Optional[str] = None
    condition: Optional[str] = None
    phone_number: Optional[str] = None
    medical_notes: Optional[str] = None
    emergency_contact: Optional[str] = None
    rehabilitation_goals: Optional[str] = None
    created_at: Optional[str] = None


class UpdateTherapistProfileInSchema(BaseModel):
    full_name: Optional[str] = Field(None, min_length=2, max_length=120)
    organization: Optional[str] = Field(None, min_length=2, max_length=200)


class UpdatePatientProfileInSchema(BaseModel):
    full_name: Optional[str] = Field(None, min_length=2, max_length=120)
    phone_number: Optional[str] = Field(None, max_length=40)
    emergency_contact: Optional[str] = Field(None, max_length=200)
    rehabilitation_goals: Optional[str] = Field(None, max_length=2000)
    preferred_language: Optional[Literal["en", "ur"]] = None


class UpdateTherapistPatientInSchema(BaseModel):
    full_name: Optional[str] = Field(None, min_length=2, max_length=120)
    age: Optional[int] = Field(None, ge=1, le=120)
    gender: Optional[str] = Field(None, min_length=1, max_length=40)
    condition: Optional[str] = Field(None, min_length=2, max_length=200)
    phone_number: Optional[str] = Field(None, max_length=40)
    medical_notes: Optional[str] = Field(None, max_length=2000)
    emergency_contact: Optional[str] = Field(None, max_length=200)
    rehabilitation_goals: Optional[str] = Field(None, max_length=2000)


class LoginResponseSchema(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    role: Literal["patient", "therapist"]
    patient: Optional[PatientOutSchema] = None
    therapist: Optional[TherapistOutSchema] = None


class LanguageUpdateSchema(BaseModel):
    preferred_language: Literal["en", "ur"]


class ExerciseAssignmentOutSchema(BaseModel):
    assignment_id: str
    patient_id: str
    exercise_id: int
    target_range: float
    default_target_angle: float = 90.0
    min_target_angle: float = 15.0
    max_target_angle: float = 180.0
    is_target_customized: bool = False
    target_angle_updated_at: Optional[str] = None
    prescribed_sets: int
    prescribed_reps: int
    status: Literal["locked", "unlocked"]
    laterality: Optional[Literal["LEFT_ONLY", "RIGHT_ONLY", "BILATERAL"]] = None


class CreateAssignmentInSchema(BaseModel):
    exercise_id: int = Field(..., ge=1, le=12)
    target_range: Optional[float] = None
    prescribed_sets: int = Field(default=3, ge=1, le=10)
    prescribed_reps: int = Field(default=12, ge=1, le=50)
    laterality: Optional[Literal["LEFT_ONLY", "RIGHT_ONLY", "BILATERAL"]] = None

    @validator("laterality", pre=True)
    def normalize_laterality_create(cls, v: Any) -> Any:
        if isinstance(v, str):
            upper = v.strip().upper()
            if upper in ("BOTH", "BOTH_SIDES", "BILATERAL", "BOTH (BILATERAL)"):
                return "BILATERAL"
            if upper in ("LEFT", "LEFT_ONLY", "LEFT_SIDE", "LEFT (UNILATERAL)"):
                return "LEFT_ONLY"
            if upper in ("RIGHT", "RIGHT_ONLY", "RIGHT_SIDE", "RIGHT (UNILATERAL)"):
                return "RIGHT_ONLY"
        return v


class UpdateAssignmentInSchema(BaseModel):
    target_range: Optional[float] = None
    prescribed_sets: Optional[int] = Field(None, ge=1, le=10)
    prescribed_reps: Optional[int] = Field(None, ge=1, le=50)
    status: Optional[Literal["locked", "unlocked"]] = None
    laterality: Optional[Literal["LEFT_ONLY", "RIGHT_ONLY", "BILATERAL"]] = None

    @validator("laterality", pre=True)
    def normalize_laterality_update(cls, v: Any) -> Any:
        if isinstance(v, str):
            upper = v.strip().upper()
            if upper in ("BOTH", "BOTH_SIDES", "BILATERAL", "BOTH (BILATERAL)"):
                return "BILATERAL"
            if upper in ("LEFT", "LEFT_ONLY", "LEFT_SIDE", "LEFT (UNILATERAL)"):
                return "LEFT_ONLY"
            if upper in ("RIGHT", "RIGHT_ONLY", "RIGHT_SIDE", "RIGHT (UNILATERAL)"):
                return "RIGHT_ONLY"
        return v


class UpdateTargetAngleInSchema(BaseModel):
    target_range: float


class TherapistAssignmentOutSchema(BaseModel):
    assignment_id: str
    patient_id: str
    exercise_id: int
    exercise_name: str
    target_range: float
    default_target_angle: float = 90.0
    min_target_angle: float = 15.0
    max_target_angle: float = 180.0
    is_target_customized: bool = False
    target_angle_updated_at: Optional[str] = None
    prescribed_sets: int
    prescribed_reps: int
    status: Literal["locked", "unlocked"]
    laterality: Optional[Literal["LEFT_ONLY", "RIGHT_ONLY", "BILATERAL"]] = None
    completed_sessions_count: int = 0


class TherapistDashboardOverviewOutSchema(BaseModel):
    active_patients_count: int
    active_patients_change: str
    adherence_rate_pct: int
    adherence_change: str
    needs_attention_count: int
    needs_attention_alerts: int
    recent_sessions_count: int


class CreateTherapistPatientInSchema(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    age: int = Field(..., ge=1, le=120)
    gender: str = Field(..., min_length=1, max_length=40)
    condition: str = Field(..., min_length=2, max_length=200)
    phone_number: Optional[str] = Field(None, max_length=40)
    medical_notes: Optional[str] = Field(None, max_length=2000)
    emergency_contact: Optional[str] = Field(None, max_length=200)
    rehabilitation_goals: Optional[str] = Field(None, max_length=2000)
    preferred_language: Literal["en", "ur"] = "en"


class TherapistPatientSummaryOutSchema(BaseModel):
    patient_id: str
    therapist_id: str
    full_name: str
    full_name_ur: Optional[str] = None
    email: str
    age: Optional[int] = None
    gender: Optional[str] = None
    phone_number: Optional[str] = None
    medical_notes: Optional[str] = None
    emergency_contact: Optional[str] = None
    rehabilitation_goals: Optional[str] = None
    created_at: Optional[str] = None
    condition: str
    care_plan_duration: str
    week_current: int
    week_total: int
    preferred_language: Literal["en", "ur"]
    avg_score: float
    adherence_rate: int
    sessions_completed: int
    sessions_target: int
    status: Literal["on_track", "attention_required", "critical", "missed_days"]
    status_label: str
    status_reason: Optional[str] = None
    last_activity: str
    score_trend: List[float] = Field(default_factory=list)
    notes: Optional[str] = None


class TherapistPatientDetailOutSchema(TherapistPatientSummaryOutSchema):
    assignments_count: int
    unlocked_assignments_count: int
    total_reps_completed: int


class TherapistRepetitionMetricOutSchema(BaseModel):
    metric_id: str
    session_id: str
    rep_no: int
    set_no: int
    form_score: Optional[float] = None
    peak_angle_deg: float
    target_angle_deg: float
    violation_flags: List[str] = Field(default_factory=list)
    temporal_classification: str = "unavailable"
    temporal_model_used: str = "LSTM"
    timestamp_ms: int = 0
    pose_snapshot: Optional[List[Dict[str, Any]]] = None
    working_side: Optional[Literal["left", "right", "bilateral"]] = None


class BilateralSessionSummarySchema(BaseModel):
    is_sequential_bilateral: bool = False
    left_reps: int = 0
    right_reps: int = 0
    left_mean_form_score: Optional[float] = None
    right_mean_form_score: Optional[float] = None
    completed_sets: int = 0
    prescribed_sets: int = 0
    prescribed_reps_per_side: int = 0
    overall_bilateral_completion_pct: int = 0


class TherapistSessionOutSchema(BaseModel):
    session_id: str
    patient_id: str
    patient_name: str
    assignment_id: str
    exercise_id: int
    exercise_name: str
    started_at: str
    completed_at: Optional[str] = None
    duration_minutes: int = 0
    rep_count: int
    sets_completed: int
    mean_form_score: Optional[float] = None
    post_session_pain: int = 0
    detected_violations: List[str] = Field(default_factory=list)
    sharing_mode: Literal["video", "report-only"] = "report-only"
    report_shared: bool = False
    video_consented: bool = False
    video_uri: Optional[str] = None
    report_pdf_uri: Optional[str] = None
    pose_evidence_uri: Optional[str] = None
    range_of_motion_avg: float = 0.0
    range_of_motion_target: float = 0.0
    scores_by_set: List[float] = Field(default_factory=list)
    assessment_report: Optional[Dict[str, Any]] = None
    therapist_feedback: Optional[str] = None
    prescribed_laterality: Optional[Literal["LEFT_ONLY", "RIGHT_ONLY", "BILATERAL"]] = None
    working_side: Optional[Literal["left", "right", "bilateral"]] = None
    bilateral_summary: Optional[BilateralSessionSummarySchema] = None


class TherapistSessionDetailOutSchema(TherapistSessionOutSchema):
    repetition_metrics: List[TherapistRepetitionMetricOutSchema] = Field(default_factory=list)
    ai_notes: List[str] = Field(default_factory=list)
    report_summary: Optional[Dict[str, Any]] = None


# ==============================================================================
# STAGE 5 SCHEMAS: AI RECOMMENDATIONS & THERAPIST RAG
# ==============================================================================


class RecommendationSupportingDataSchema(BaseModel):
    form_score_trend: List[float] = Field(default_factory=list)
    avg_form_score: float = 0.0
    reps_completed: int = 0
    adherence_pct: int = 0
    latest_pain_score: int = 0
    recent_flags: List[Dict[str, Any]] = Field(default_factory=list)
    last_therapist_note: Optional[str] = None


class RecommendationDecisionHistoryOutSchema(BaseModel):
    history_id: str
    recommendation_id: str
    patient_id: str
    therapist_id: str
    previous_status: str
    new_status: str
    decision: str
    previous_prescription: Optional[str] = None
    new_prescription: Optional[str] = None
    rejection_reason: Optional[str] = None
    created_at: str


class TherapistRecommendationOutSchema(BaseModel):
    recommendation_id: str
    patient_id: str
    patient_name: str
    therapist_id: str
    created_at: str
    exercise_id: int
    exercise_name: str
    synopsis: str
    prescribed_sets: int
    prescribed_reps: int
    progression_note: str
    rest_seconds: int
    ai_rationale: str
    warning_to_monitor: str
    status: Literal["draft", "approved", "rejected", "modified"]
    decision: Optional[str] = None
    approved_by: Optional[str] = None
    reviewed_at: Optional[str] = None
    rejection_reason: Optional[str] = None
    supporting_data: RecommendationSupportingDataSchema
    decision_history: List[RecommendationDecisionHistoryOutSchema] = Field(default_factory=list)


class ApproveRecommendationInSchema(BaseModel):
    prescribed_sets: Optional[int] = Field(None, ge=1, le=10)
    prescribed_reps: Optional[int] = Field(None, ge=1, le=50)
    target_range: Optional[float] = Field(None, gt=0, le=180)
    progression_note: Optional[str] = None
    rest_seconds: Optional[int] = Field(None, ge=10, le=300)


class RejectRecommendationInSchema(BaseModel):
    reason: str = Field(..., min_length=3)


class TherapistRAGCitationSchema(BaseModel):
    source_id: str
    label_en: str
    label_ur: Optional[str] = None
    section: Optional[str] = None


class TherapistRAGQueryInSchema(BaseModel):
    question: str = Field(..., min_length=3)
    patient_id: Optional[str] = None
    language: Literal["en", "ur"] = "en"


class TherapistRAGQueryOutSchema(BaseModel):
    answer_en: str
    answer_ur: str
    citations: List[TherapistRAGCitationSchema] = Field(default_factory=list)
    patient_context_applied: bool = False
    clinical_evidence_level: str = "Verified Clinical Guidelines"


class RepetitionMetricInSchema(BaseModel):
    rep_no: int
    set_no: int = 1
    form_score: Optional[float] = None
    peak_angle_deg: float
    target_angle_deg: float
    violation_flags: List[str] = Field(default_factory=list)
    temporal_classification: Literal["correct", "incorrect", "unavailable"] = (
        "unavailable"
    )
    temporal_model_used: str = "LSTM"
    timestamp_ms: int
    working_side: Optional[Literal["left", "right", "bilateral"]] = None


class CreateSessionInSchema(BaseModel):
    assignment_id: str
    exercise_id: int
    started_at: str
    completed_at: str
    rep_count: int
    sets_completed: int
    mean_form_score: Optional[float] = None
    post_session_pain: int = 0
    repetition_metrics: List[RepetitionMetricInSchema]
    detected_violations: List[Dict[str, Any]] = Field(default_factory=list)
    assessment_report: Optional[Dict[str, Any]] = None
    working_side: Optional[Literal["left", "right", "bilateral"]] = None


class SharePreferenceInSchema(BaseModel):
    mode: Literal["video", "report-only"]
    consent_given: bool
    video_uri: Optional[str] = None
    pose_evidence_uri: Optional[str] = None
    summary_metrics: Dict[str, Any]


class RAGAskInSchema(BaseModel):
    question: str
    language: Literal["en", "ur"] = "en"


class CoachSpeechInSchema(BaseModel):
    text: str = Field(..., max_length=1500)
    language: Literal["en", "ur"] = "en"
    voice_name: Optional[str] = None
    rate: Optional[str] = None
    pitch: Optional[str] = None


class CoachSpeechOutSchema(BaseModel):
    spoken: bool
    mode: str
    language: str
    voice_name: str
    text: str
    audio_base64: Optional[str] = None
    audio_format: str = "audio/mpeg"
    cached: bool = False
    message: Optional[str] = None


class CoachTranscribeInSchema(BaseModel):
    audio_base64: str
    language: Literal["en", "ur"] = "en"
    audio_format: str = "audio/wav"


class CoachTranscribeOutSchema(BaseModel):
    transcribed: bool
    text: str
    language: str
    mode: str
    confidence: Optional[float] = None
    message: Optional[str] = None


class CoachMessageInSchema(BaseModel):
    message: str
    language: Literal["en", "ur"] = "en"
    exercise_id: Optional[int] = None
    phase: Optional[str] = None
    rep_count: Optional[int] = None
    form_score: Optional[float] = None


class CoachMessageOutSchema(BaseModel):
    reply_en: str
    reply_ur: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    suggested_actions: List[Dict[str, Any]] = Field(default_factory=list)
    refused_autonomous_prescription: bool = False
    speech_prompt_en: Optional[str] = None
    speech_prompt_ur: Optional[str] = None


class ProtocolRuleApprovalInSchema(BaseModel):
    rule_id: str
    approved_threshold: Optional[float] = None
    approved_min: Optional[float] = None
    approved_max: Optional[float] = None
    severity: Literal["info", "mild", "moderate", "stop_session"]
    correction_en: Optional[str] = None
    correction_ur: Optional[str] = None
    cooldown_ms: Optional[int] = Field(None, ge=1000, le=60000)
    requires_session_pause: Optional[bool] = None
    requires_therapist_review: Optional[bool] = None


class UpdateExerciseProtocolInSchema(BaseModel):
    protocol_version: str = Field(..., min_length=1)
    therapist_approved_purpose_en: Optional[str] = None
    therapist_approved_purpose_ur: Optional[str] = None
    breathing_instructions_en: Optional[str] = None
    breathing_instructions_ur: Optional[str] = None
    easier_variation_en: Optional[str] = None
    easier_variation_ur: Optional[str] = None
    approved_movement_parameters: Optional[Dict[str, Any]] = None
    rules: Optional[List[Dict[str, Any]]] = None


class ApproveExerciseProtocolInSchema(BaseModel):
    protocol_version: str = Field(..., min_length=1)
    therapist_approved_purpose_en: Optional[str] = None
    therapist_approved_purpose_ur: Optional[str] = None
    breathing_instructions_en: Optional[str] = None
    breathing_instructions_ur: Optional[str] = None
    easier_variation_en: Optional[str] = None
    easier_variation_ur: Optional[str] = None
    approved_movement_parameters: Optional[Dict[str, Any]] = None
    approved_rules: List[ProtocolRuleApprovalInSchema] = Field(default_factory=list)


class TherapistSessionFeedbackInSchema(BaseModel):
    feedback_text: str = Field(..., min_length=3, max_length=2000)


class NotificationOutSchema(BaseModel):
    notification_id: str
    recipient_role: Literal["patient", "therapist"]
    recipient_id: str
    category: Literal["assignment", "session", "report", "progress", "recommendation"]
    title: str
    message: str
    related_entity_id: Optional[str] = None
    is_read: bool
    created_at: str


class PatientCredentialsUpdateInSchema(BaseModel):
    current_password: str = Field(..., min_length=1)
    new_email: Optional[str] = None
    new_password: Optional[str] = None
    confirm_password: Optional[str] = None

