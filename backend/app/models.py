"""
SQLAlchemy 2 ORM models strictly matching Figure 3 (Conceptual ERD, page 13)
of the RehabIQ FYP Proposal.
"""

from datetime import datetime
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class TherapistModel(Base):
    __tablename__ = "therapist"

    therapist_id = Column(String, primary_key=True, index=True)
    full_name = Column(String, nullable=False)
    organization = Column(String, nullable=False)
    login_email = Column(String, unique=True, nullable=False, index=True)
    password_hash = Column(String, nullable=False)

    patients = relationship("PatientModel", back_populates="therapist")


class PatientModel(Base):
    __tablename__ = "patient"

    patient_id = Column(String, primary_key=True, index=True)
    therapist_id = Column(
        String, ForeignKey("therapist.therapist_id"), nullable=False
    )
    full_name = Column(String, nullable=False)
    full_name_ur = Column(String, nullable=True)
    email = Column(String, unique=True, nullable=False, index=True)
    password_hash = Column(String, nullable=False)
    preferred_language = Column(String, default="en", nullable=False)
    age = Column(Integer, nullable=True)
    gender = Column(String, nullable=True)
    condition = Column(String, nullable=True)
    phone_number = Column(String, nullable=True)
    medical_notes = Column(Text, nullable=True)
    emergency_contact = Column(String, nullable=True)
    rehabilitation_goals = Column(Text, nullable=True)
    created_at = Column(
        String, default=lambda: datetime.utcnow().isoformat(), nullable=True
    )

    therapist = relationship("TherapistModel", back_populates="patients")
    assignments = relationship(
        "ExerciseAssignmentModel", back_populates="patient"
    )
    recommendations = relationship(
        "RecommendationModel", back_populates="patient"
    )


class ExerciseModel(Base):
    __tablename__ = "exercise"

    exercise_id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, nullable=False)
    target_area = Column(String, nullable=False)
    capture_view = Column(String, nullable=False)
    default_target_range = Column(Float, nullable=False)

    assignments = relationship(
        "ExerciseAssignmentModel", back_populates="exercise"
    )


class ExerciseAssignmentModel(Base):
    __tablename__ = "exercise_assignment"

    assignment_id = Column(String, primary_key=True, index=True)
    patient_id = Column(String, ForeignKey("patient.patient_id"), nullable=False)
    exercise_id = Column(
        Integer, ForeignKey("exercise.exercise_id"), nullable=False
    )
    target_range = Column(Float, nullable=False)
    prescribed_sets = Column(Integer, default=3, nullable=False)
    prescribed_reps = Column(Integer, default=12, nullable=False)
    status = Column(String, default="locked", nullable=False)  # 'locked' | 'unlocked'
    # Nullable for backwards compatibility with assignments predating side prescriptions.
    laterality = Column(String, nullable=True)  # LEFT_ONLY | RIGHT_ONLY | BILATERAL
    # Nullable for backwards compatibility with legacy assignments predating custom target angles.
    custom_target_angle = Column(Float, nullable=True)
    target_angle_updated_at = Column(String, nullable=True)

    patient = relationship("PatientModel", back_populates="assignments")
    exercise = relationship("ExerciseModel", back_populates="assignments")
    sessions = relationship("SessionModel", back_populates="assignment")


class SessionModel(Base):
    __tablename__ = "session"

    session_id = Column(String, primary_key=True, index=True)
    assignment_id = Column(
        String, ForeignKey("exercise_assignment.assignment_id"), nullable=False
    )
    started_at = Column(String, nullable=False)
    completed_at = Column(String, nullable=True)
    rep_count = Column(Integer, default=0, nullable=False)
    sets_completed = Column(Integer, default=1, nullable=False)
    mean_form_score = Column(Float, nullable=True)
    post_session_pain = Column(Integer, default=0, nullable=False)
    detected_violations = Column(JSON, default=list)
    assessment_report = Column(JSON, nullable=True)
    therapist_feedback = Column(Text, nullable=True)
    prescribed_laterality = Column(String, nullable=True)
    working_side = Column(String, nullable=True)

    assignment = relationship(
        "ExerciseAssignmentModel", back_populates="sessions"
    )
    repetition_metrics = relationship(
        "RepetitionMetricModel", back_populates="session"
    )
    share_preference = relationship(
        "SharePreferenceModel", back_populates="session", uselist=False
    )
    report = relationship(
        "ReportModel", back_populates="session", uselist=False
    )


class RepetitionMetricModel(Base):
    __tablename__ = "repetition_metric"

    metric_id = Column(String, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("session.session_id"), nullable=False)
    rep_no = Column(Integer, nullable=False)
    set_no = Column(Integer, default=1, nullable=False)
    form_score = Column(Float, nullable=True)
    peak_angle_deg = Column(Float, default=0.0, nullable=False)
    target_angle_deg = Column(Float, default=90.0, nullable=False)
    violation_flags = Column(JSON, default=list)
    temporal_classification = Column(String, default="unavailable")
    temporal_model_used = Column(String, default="LSTM")
    timestamp_ms = Column(Integer, default=0)
    working_side = Column(String, nullable=True)

    session = relationship("SessionModel", back_populates="repetition_metrics")


class SharePreferenceModel(Base):
    __tablename__ = "share_preference"

    share_id = Column(String, primary_key=True, index=True)
    session_id = Column(
        String, ForeignKey("session.session_id"), unique=True, nullable=False
    )
    mode = Column(String, nullable=False)  # 'video' | 'report-only'
    consent_given = Column(Boolean, default=False, nullable=False)
    video_uri = Column(String, nullable=True)

    session = relationship("SessionModel", back_populates="share_preference")


class ReportModel(Base):
    __tablename__ = "report"

    report_id = Column(String, primary_key=True, index=True)
    session_id = Column(
        String, ForeignKey("session.session_id"), unique=True, nullable=False
    )
    summary_metrics = Column(JSON, nullable=False)
    pose_evidence_uri = Column(String, nullable=True)
    generated_at = Column(
        String, default=lambda: datetime.utcnow().isoformat(), nullable=False
    )

    session = relationship("SessionModel", back_populates="report")


class RecommendationModel(Base):
    __tablename__ = "recommendation"

    recommendation_id = Column(String, primary_key=True, index=True)
    patient_id = Column(String, ForeignKey("patient.patient_id"), nullable=False)
    exercise_id = Column(Integer, ForeignKey("exercise.exercise_id"), nullable=True)
    approved_by = Column(
        String, ForeignKey("therapist.therapist_id"), nullable=True
    )
    draft_text = Column(Text, nullable=False)
    status = Column(String, default="draft", nullable=False)  # 'draft' | 'approved' | 'rejected' | 'modified'
    prescribed_sets = Column(Integer, default=3, nullable=True)
    prescribed_reps = Column(Integer, default=12, nullable=True)
    target_range = Column(Float, default=45.0, nullable=True)
    progression_note = Column(Text, nullable=True)
    rest_seconds = Column(Integer, default=60, nullable=True)
    ai_rationale = Column(Text, nullable=True)
    warning_to_monitor = Column(Text, nullable=True)
    decision = Column(String, nullable=True)  # 'approved' | 'rejected' | 'modified'
    reviewed_at = Column(String, nullable=True)
    rejection_reason = Column(Text, nullable=True)
    created_at = Column(
        String, default=lambda: datetime.utcnow().isoformat(), nullable=False
    )

    patient = relationship("PatientModel", back_populates="recommendations")
    exercise = relationship("ExerciseModel")
    decision_history = relationship(
        "RecommendationDecisionHistoryModel",
        back_populates="recommendation",
        order_by="RecommendationDecisionHistoryModel.created_at.desc()",
        cascade="all, delete-orphan",
    )


class RecommendationDecisionHistoryModel(Base):
    """
    Append-only audit trail preserving all clinical review decisions,
    rejections, modifications, and prescription alterations over time.
    Records can never be overwritten or silently erased.
    """
    __tablename__ = "recommendation_decision_history"

    history_id = Column(String, primary_key=True, index=True)
    recommendation_id = Column(
        String, ForeignKey("recommendation.recommendation_id"), nullable=False, index=True
    )
    patient_id = Column(String, ForeignKey("patient.patient_id"), nullable=False, index=True)
    therapist_id = Column(
        String, ForeignKey("therapist.therapist_id"), nullable=False, index=True
    )
    previous_status = Column(String, nullable=False)
    new_status = Column(String, nullable=False)
    decision = Column(String, nullable=False)  # 'approved' | 'modified' | 'rejected'
    previous_prescription = Column(Text, nullable=True)  # JSON-encoded parameters
    new_prescription = Column(Text, nullable=True)  # JSON-encoded parameters
    rejection_reason = Column(Text, nullable=True)
    created_at = Column(
        String, default=lambda: datetime.utcnow().isoformat(), nullable=False
    )

    recommendation = relationship("RecommendationModel", back_populates="decision_history")
    patient = relationship("PatientModel")
    therapist = relationship("TherapistModel")


class ExerciseProtocolModel(Base):
    """
    Therapist-governed exercise protocol definitions for the five supported MobiPhysio exercises.
    Unapproved protocols/rules remain strictly pending and are never activated on patients.
    """
    __tablename__ = "exercise_protocol"

    protocol_id = Column(String, primary_key=True, index=True)
    exercise_id = Column(Integer, ForeignKey("exercise.exercise_id"), unique=True, nullable=False)
    onnx_exercise_id = Column(Integer, nullable=False)
    exercise_key = Column(String, nullable=False)
    protocol_version = Column(String, default="1.0.0-draft", nullable=False)
    requires_therapist_approval = Column(Boolean, default=True, nullable=False)
    approval_status = Column(String, default="pending", nullable=False)
    approving_therapist_id = Column(String, ForeignKey("therapist.therapist_id"), nullable=True)
    approving_therapist_name = Column(String, nullable=True)
    approved_at = Column(String, nullable=True)
    protocol_payload = Column(JSON, nullable=False)
    updated_at = Column(String, default=lambda: datetime.utcnow().isoformat(), nullable=False)


class ProtocolAuditLogModel(Base):
    """Append-only audit trail for physiotherapist protocol configuration and approvals."""
    __tablename__ = "protocol_audit_log"

    audit_id = Column(String, primary_key=True, index=True)
    protocol_id = Column(String, ForeignKey("exercise_protocol.protocol_id"), nullable=False, index=True)
    exercise_id = Column(Integer, nullable=False)
    therapist_id = Column(String, ForeignKey("therapist.therapist_id"), nullable=False)
    action = Column(String, nullable=False)  # 'configured' | 'approved' | 'rejected'
    protocol_version = Column(String, nullable=False)
    details = Column(JSON, nullable=True)
    created_at = Column(String, default=lambda: datetime.utcnow().isoformat(), nullable=False)


class NotificationModel(Base):
    """Persistent clinical & progress notifications for both patients and therapists."""
    __tablename__ = "notification"

    notification_id = Column(String, primary_key=True, index=True)
    recipient_role = Column(String, nullable=False, index=True)  # 'patient' | 'therapist'
    recipient_id = Column(String, nullable=False, index=True)
    category = Column(String, nullable=False)  # 'assignment' | 'session' | 'report' | 'progress' | 'recommendation'
    title = Column(String, nullable=False)
    message = Column(Text, nullable=False)
    related_entity_id = Column(String, nullable=True)
    is_read = Column(Boolean, default=False, nullable=False)
    created_at = Column(String, default=lambda: datetime.utcnow().isoformat() + "Z", nullable=False)
