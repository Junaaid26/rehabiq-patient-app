import React, { useEffect, useRef, useState } from 'react';
import {
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { BilingualHeader } from '../../components/common/BilingualHeader';
import { FormByRepetitionChart } from '../../components/session/FormByRepetitionChart';
import { useAppContext } from '../../context/AppContext';
import { RehabIQTheme } from '../../theme';
import {
  ExerciseSessionRecord,
  ExerciseWithAssignment,
  SharingMode,
} from '../../types';

export interface SessionSummaryScreenProps {
  session: ExerciseSessionRecord;
  exercise: ExerciseWithAssignment;
  recordedVideoUri?: string | null;
  scrollToDetails?: boolean;
  scrollOffsetY?: number;
  onDone: () => void;
}

/**
 * Implements Reference 3B (Clean Session Completion & Summary Screen)
 * while preserving Form by Repetition chart, AI form flags, pain rating,
 * and patient-controlled Option 1 (Share Original Video) vs Option 2 (Report Only).
 */
export const SessionSummaryScreen: React.FC<SessionSummaryScreenProps> = ({
  session,
  exercise,
  recordedVideoUri,
  scrollToDetails = false,
  scrollOffsetY,
  onDone,
}) => {
  const scrollRef = useRef<ScrollView | null>(null);
  const {
    patient,
    strings,
    language,
    submitSharingChoice,
    revokeSharingChoice,
    isRTL,
  } = useAppContext();

  useEffect(() => {
    if (typeof scrollOffsetY === 'number') {
      const timer = setTimeout(() => {
        scrollRef.current?.scrollTo({ y: scrollOffsetY, animated: false });
      }, 120);
      return () => clearTimeout(timer);
    }
    if (scrollToDetails) {
      const timer = setTimeout(() => {
        scrollRef.current?.scrollTo({ y: 460, animated: false });
      }, 200);
      return () => clearTimeout(timer);
    } else {
      scrollRef.current?.scrollTo({ y: 0, animated: false });
    }
  }, [scrollOffsetY, scrollToDetails]);
  const isUr = language === 'ur';

  const firstName = isUr
    ? (patient?.full_name_ur ?? patient?.full_name ?? 'مریض')
    : (patient?.full_name?.split(' ')[0] ?? 'Patient');

  const [painScore, setPainScore] = useState<number>(
    session.post_session_pain ?? 2,
  );
  const hasLocalVideo = Boolean(recordedVideoUri || session.share_preference?.video_uri);
  const [selectedSharingMode, setSelectedSharingMode] =
    useState<SharingMode>(
      session.share_preference?.mode ?? (hasLocalVideo ? 'video' : 'report-only'),
    );
  const [consentGiven, setConsentGiven] = useState<boolean>(
    session.share_preference ? Boolean(session.share_preference.consent_given) : true,
  );
  const [shareStatusMessage, setShareStatusMessage] = useState<string | null>(
    null,
  );
  const [shareErrorMessage, setShareErrorMessage] = useState<string | null>(
    null,
  );
  const [submitting, setSubmitting] = useState<boolean>(false);
  const autoSharedSessionIdRef = useRef<string | null>(null);

  // Automatically share completed session report and recorded video with the assigned physiotherapist
  useEffect(() => {
    if (autoSharedSessionIdRef.current === session.session_id) {
      return;
    }
    const alreadySharedWithVideo =
      session.share_preference?.consent_given === true &&
      (session.share_preference.mode === 'video' || !recordedVideoUri);
    if (alreadySharedWithVideo) {
      autoSharedSessionIdRef.current = session.session_id;
      setShareStatusMessage(
        session.share_preference?.mode === 'video'
          ? isUr
            ? 'ویڈیو اور سیشن رپورٹ فزیو تھراپسٹ کے ساتھ شیئر ہو چکی ہے۔'
            : 'Session report and exercise video shared with your physiotherapist.'
          : isUr
            ? 'سیشن رپورٹ فزیو تھراپسٹ کے ساتھ شیئر ہو چکی ہے۔'
            : 'Session report shared with your physiotherapist.',
      );
      return;
    }

    autoSharedSessionIdRef.current = session.session_id;
    let cancelled = false;
    const autoMode: SharingMode = recordedVideoUri ? 'video' : 'report-only';
    setSelectedSharingMode(autoMode);
    setConsentGiven(true);
    setSubmitting(true);
    setShareErrorMessage(null);
    setShareStatusMessage(
      autoMode === 'video'
        ? isUr
          ? 'رپورٹ اور ورزش کی ویڈیو خودکار طور پر شیئر ہو رہی ہے...'
          : 'Automatically sharing report and exercise video...'
        : isUr
          ? 'سیشن رپورٹ خودکار طور پر شیئر ہو رہی ہے...'
          : 'Automatically sharing clinical report with your physiotherapist...',
    );

    void submitSharingChoice({
      session,
      mode: autoMode,
      consentGiven: true,
      localVideoUri: recordedVideoUri ?? null,
      onUploadProgress: pct => {
        if (!cancelled) {
          setShareStatusMessage(
            isUr
              ? `ورزش کی ویڈیو اپ لوڈ ہو رہی ہے (${pct}%)...`
              : `Uploading exercise video (${pct}%)...`,
          );
        }
      },
    })
      .then(result => {
        if (cancelled) return;
        setShareStatusMessage(
          result.originalVideoUploaded
            ? isUr
              ? 'رپورٹ اور ورزش کی ویڈیو فزیو تھراپسٹ کے ساتھ خودکار طور پر شیئر ہو گئی۔'
              : 'Automatically shared exercise video & report with your physiotherapist.'
            : isUr
              ? 'سیشن رپورٹ فزیو تھراپسٹ کے ساتھ خودکار طور پر شیئر ہو گئی۔'
              : 'Automatically shared clinical report with your physiotherapist.',
        );
      })
      .catch(err => {
        if (cancelled) return;
        setShareStatusMessage(null);
        setShareErrorMessage(
          err instanceof Error
            ? err.message
            : 'Automatic sharing failed. Tap Done to retry.',
        );
      })
      .finally(() => {
        if (!cancelled) {
          setSubmitting(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [isUr, recordedVideoUri, session, submitSharingChoice]);

  const totalRepsDisplay = session.rep_count;
  const avgFormDisplay =
    session.mean_form_score !== null ? `${session.mean_form_score}%` : '—';

  const painSeverityLabel =
    painScore === 0
      ? strings.sessionSummary.noPain
      : painScore <= 3
        ? strings.sessionSummary.mildPain
        : painScore <= 6
          ? strings.sessionSummary.moderatePain
          : strings.sessionSummary.severePain;

  const displayExerciseName = isUr
    ? (session.exercise_name_ur ?? exercise.name_ur)
    : (exercise.clinical_alias ?? session.exercise_name);

  const handleConfirmAndDone = async () => {
    setSubmitting(true);
    setShareErrorMessage(null);

    if (!consentGiven) {
      setShareStatusMessage(
        isUr
          ? 'سیشن نجی رکھا گیا ہے (فزیو تھراپسٹ کے ساتھ شیئر نہیں کیا گیا)۔'
          : 'Keeping session private (withheld from physiotherapist)...',
      );
      try {
        if (session.share_preference?.consent_given) {
          await revokeSharingChoice(session.session_id);
        }
        onDone();
      } catch (err) {
        setShareStatusMessage(null);
        setShareErrorMessage(
          err instanceof Error
            ? err.message
            : 'Failed to update privacy setting on backend.',
        );
      } finally {
        setSubmitting(false);
      }
      return;
    }

    setShareStatusMessage(
      selectedSharingMode === 'video'
        ? isUr
          ? 'ویڈیو اپ لوڈ ہو رہی ہے...'
          : 'Uploading exercise video...'
        : isUr
          ? 'رپورٹ محفوظ اور شیئر کی جا رہی ہے...'
          : 'Saving and sharing clinical report...',
    );
    try {
      const updatedSession: ExerciseSessionRecord = {
        ...session,
        post_session_pain: painScore,
      };
      const candidateVideoUri =
        selectedSharingMode === 'video'
          ? (recordedVideoUri ?? session.share_preference?.video_uri ?? null)
          : null;
      const result = await submitSharingChoice({
        session: updatedSession,
        mode: selectedSharingMode,
        consentGiven,
        localVideoUri: candidateVideoUri,
      });

      setShareStatusMessage(
        result.originalVideoUploaded
          ? isUr
            ? 'اصل ویڈیو اور سیشن رپورٹ فزیو تھراپسٹ کے ساتھ شیئر ہو گئی۔'
            : 'Shared Original Video + Session Report with your physiotherapist.'
          : isUr
            ? 'تفصیلی سیشن رپورٹ فزیو تھراپسٹ کے ساتھ شیئر ہو گئی (ویڈیو اپ لوڈ نہیں کی گئی)۔'
            : 'Shared Detailed Report Only (scores, reps, errors, timestamps & 17-joint pose evidence — original video NOT uploaded).',
      );
      onDone();
    } catch (err) {
      setShareStatusMessage(null);
      setShareErrorMessage(
        err instanceof Error
          ? err.message
          : 'Failed to submit sharing preference to backend.',
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <View style={styles.safeArea}>
      <BilingualHeader
        titleEn={strings.sessionSummary.headerTitle}
        titleUr={strings.sessionSummary.headerTitleUr}
        onBack={onDone}
      />

      <ScrollView
        ref={scrollRef}
        style={styles.scrollView}
        contentContainerStyle={[
          styles.scrollContent,
          isRTL && styles.rtlContainer,
        ]}
        scrollEnabled={true}
        bounces={true}
        alwaysBounceVertical={true}
        showsVerticalScrollIndicator={true}
        nestedScrollEnabled={true}
        directionalLockEnabled={true}
        keyboardShouldPersistTaps="handled">
        {/* ================================================================= */}
        {/* 1. REFERENCE 3B HERO COMPLETION BADGE & HEADLINE                   */}
        {/* ================================================================= */}
        <View style={styles.heroCompletionSection}>
          <View style={styles.checkOuterHalo}>
            <View style={styles.checkInnerCircle}>
              <Text style={styles.checkIconLarge}>✓</Text>
            </View>
          </View>

          <Text style={styles.workoutCompleteHeadline}>
            {strings.sessionSummary.workoutCompleteHeadline}
          </Text>
          <Text style={styles.wellDoneSubtitle}>
            {strings.sessionSummary.wellDonePrefix}, {firstName}!{' '}
            {strings.sessionSummary.betterControlSub}
          </Text>

          {/* Inline Duration & Exercise Metadata Pill Row (Reference 3B) */}
          <View
            style={[
              styles.inlineMetaRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <Text style={styles.inlineMetaItem}>
              ⏱ {session.sets_completed} {strings.sessionSummary.setsSuffix} •{' '}
              {totalRepsDisplay} {strings.dashboard.repsUnit}
            </Text>
            <Text style={styles.inlineMetaItem}>
              🏃 {displayExerciseName}
            </Text>
          </View>

          {/* Dominant Centered Summary Card (Reference 3B Center Card) */}
          <View style={styles.centerAchievementCard}>
            <View style={styles.achievementIconCircle}>
              <Text style={styles.achievementIconText}>✦</Text>
            </View>
            <Text style={styles.achievementBigNumber}>{totalRepsDisplay}</Text>
            <Text style={styles.achievementSubLabel}>
              {strings.sessionSummary.sessionsCompletedSub}
            </Text>
            <View style={styles.achievementScorePill}>
              <Text style={styles.achievementScorePillText}>
                {strings.sessionSummary.avgFormLabel}: {avgFormDisplay}
              </Text>
            </View>
          </View>
        </View>

        {/* ================================================================= */}
        {/* 2. TOTAL REPS & AVG FORM SUMMARY ROW                               */}
        {/* ================================================================= */}
        <View
          style={[
            styles.statsRow,
            isRTL ? styles.rowReverse : styles.rowNormal,
          ]}>
          <View style={styles.statCard}>
            <Text style={[styles.statLabel, isUr && styles.textRight]}>
              {strings.sessionSummary.totalRepsLabel}
            </Text>
            <View style={styles.statValueBaseline}>
              <Text style={styles.statBigValue}>{totalRepsDisplay}</Text>
              <Text style={styles.statSubInline}>
                {' '}
                {session.sets_completed} {strings.sessionSummary.setsSuffix}
              </Text>
            </View>
          </View>

          <View style={styles.statCard}>
            <Text style={[styles.statLabel, isUr && styles.textRight]}>
              {strings.sessionSummary.avgFormLabel}
            </Text>
            <View style={styles.statValueBaseline}>
              <Text style={styles.statBigValue}>{avgFormDisplay}</Text>
            </View>
          </View>
        </View>

        {/* ================================================================= */}
        {/* 2C. PHYSIOTHERAPIST CLINICAL FEEDBACK (Synced from Backend)       */}
        {/* ================================================================= */}
        {session.therapist_feedback ? (
          <View style={styles.card} testID="therapist-feedback-card">
            <Text style={[styles.cardTitle, isUr && styles.textRight]}>
              {isUr
                ? 'فزیو تھراپسٹ کا طبی مشورہ'
                : 'Physiotherapist Review & Feedback'}
            </Text>
            <Text
              style={[
                styles.noFlagsText,
                { marginTop: 6, color: RehabIQTheme.colors.textPrimary, fontWeight: '600' },
                isUr && styles.textRight,
              ]}>
              {session.therapist_feedback}
            </Text>
          </View>
        ) : null}

        {/* ================================================================= */}
        {/* 2B. BILATERAL PERFORMANCE BREAKDOWN (Single Source of Truth)       */}
        {/* ================================================================= */}
        {session.bilateral_summary?.is_sequential_bilateral ? (
          <View style={styles.card} testID="bilateral-summary-card">
            <Text style={[styles.statLabel, { marginBottom: 8 }, isUr && styles.textRight]}>
              {strings.bilateral.reportTitle}
            </Text>
            <View style={[styles.statsRow, { marginBottom: 8 }]}>
              <View style={styles.statCard}>
                <Text style={styles.statLabel}>{strings.sessionSummary.totalRepsLabel}</Text>
                <Text style={styles.statBigValue} testID="summary-bilateral-total-reps">
                  {session.bilateral_summary.left_reps + session.bilateral_summary.right_reps}
                </Text>
                <Text style={styles.statSubInline}>
                  {strings.bilateral.reportLeftReps}: {session.bilateral_summary.left_reps} •{' '}
                  {strings.bilateral.reportRightReps}: {session.bilateral_summary.right_reps}
                </Text>
              </View>
              <View style={styles.statCard}>
                <Text style={styles.statLabel}>{strings.sessionSummary.avgFormLabel}</Text>
                <Text style={styles.statBigValue} testID="summary-bilateral-overall-form">
                  {avgFormDisplay}
                </Text>
                <Text style={styles.statSubInline}>
                  {strings.bilateral.reportCompletionPct}:{' '}
                  {session.bilateral_summary.overall_bilateral_completion_pct}%
                </Text>
              </View>
            </View>
            <View style={[styles.statsRow, { marginBottom: 8 }]}>
              <View style={styles.statCard}>
                <Text style={styles.statLabel}>{strings.bilateral.reportLeftReps}</Text>
                <Text style={styles.statBigValue} testID="summary-left-reps">
                  {session.bilateral_summary.left_reps}
                </Text>
                <Text style={styles.statSubInline} testID="summary-left-form">
                  {strings.bilateral.reportLeftForm}:{' '}
                  {session.bilateral_summary.left_mean_form_score !== null
                    ? `${session.bilateral_summary.left_mean_form_score}%`
                    : '—'}
                </Text>
              </View>
              <View style={styles.statCard}>
                <Text style={styles.statLabel}>{strings.bilateral.reportRightReps}</Text>
                <Text style={styles.statBigValue} testID="summary-right-reps">
                  {session.bilateral_summary.right_reps}
                </Text>
                <Text style={styles.statSubInline} testID="summary-right-form">
                  {strings.bilateral.reportRightForm}:{' '}
                  {session.bilateral_summary.right_mean_form_score !== null
                    ? `${session.bilateral_summary.right_mean_form_score}%`
                    : '—'}
                </Text>
              </View>
            </View>
            <View style={styles.statsRow}>
              <View style={styles.statCard}>
                <Text style={styles.statLabel}>{strings.bilateral.reportCompletedSets}</Text>
                <Text style={styles.statBigValue} testID="summary-completed-sets">
                  {session.bilateral_summary.completed_sets} / {session.bilateral_summary.prescribed_sets}
                </Text>
              </View>
              <View style={styles.statCard}>
                <Text style={styles.statLabel}>{strings.bilateral.reportCompletionPct}</Text>
                <Text style={styles.statBigValue} testID="summary-completion-pct">
                  {session.bilateral_summary.overall_bilateral_completion_pct}%
                </Text>
              </View>
            </View>
          </View>
        ) : null}

        {/* ================================================================= */}
        {/* 3. FORM BY REPETITION CHART                                        */}
        {/* ================================================================= */}
        <FormByRepetitionChart
          metrics={session.repetition_metrics}
          title={strings.sessionSummary.formByRepetitionTitle}
          subtitle={strings.sessionSummary.scoreOutOf100}
          legendLabel={strings.sessionSummary.goodFormLegend}
        />

        {/* ================================================================= */}
        {/* 4. MOMENTS TO REVIEW (AI-Detected Form Flags)                      */}
        {/* ================================================================= */}
        <View style={styles.card}>
          <View
            style={[
              styles.cardHeaderRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <View style={isRTL ? styles.alignRight : styles.alignLeft}>
              <Text style={styles.cardTitle}>
                {session.detected_violations.length}{' '}
                {strings.sessionSummary.momentsToReviewTitle}
              </Text>
              <Text style={styles.cardSubtitle}>
                {strings.sessionSummary.aiDetectedFormFlags}
              </Text>
            </View>
            <Text style={styles.viewAllLink}>
              {strings.sessionSummary.viewAll}
            </Text>
          </View>

          {session.detected_violations.length === 0 ? (
            <Text style={[styles.noFlagsText, isUr && styles.textRight]}>
              {strings.sessionSummary.noFlagsDetected}
            </Text>
          ) : (
            session.detected_violations.map((flag, idx) => {
              const isNeedsFocus = flag.severity === 'Needs focus';
              return (
                <View
                  key={`${flag.code}-${idx}`}
                  style={[
                    styles.flagRow,
                    isRTL ? styles.rowReverse : styles.rowNormal,
                    idx < session.detected_violations.length - 1 &&
                      styles.flagRowBorder,
                  ]}>
                  <View style={styles.flagRepCircle}>
                    <Text style={styles.flagRepText}>
                      {String(flag.rep_no).padStart(2, '0')}
                    </Text>
                  </View>

                  <View
                    style={[
                      styles.flagCenter,
                      isRTL ? styles.alignRight : styles.alignLeft,
                    ]}>
                    <Text style={[styles.flagTitle, isUr && styles.textRight]}>
                      {isUr ? flag.title_ur : flag.title_en}
                    </Text>
                    {isUr ? (
                      <Text style={styles.hiddenA11y}>{flag.title_en}</Text>
                    ) : null}
                    <Text style={styles.flagMeta}>
                      {strings.liveTracking.setPrefix} {flag.set_no} •{' '}
                      {strings.liveTracking.repLabel} {flag.rep_no}
                    </Text>
                  </View>

                  <View
                    style={[
                      styles.severityBadge,
                      isNeedsFocus ? styles.badgeNeedsFocus : styles.badgeMild,
                    ]}>
                    <Text
                      style={[
                        styles.severityText,
                        isNeedsFocus
                          ? styles.textNeedsFocus
                          : styles.textMild,
                      ]}>
                      {flag.severity}
                    </Text>
                  </View>
                </View>
              );
            })
          )}
        </View>

        {/* ================================================================= */}
        {/* 5. POST-SESSION PAIN RATING (0 - 10)                               */}
        {/* ================================================================= */}
        <View style={styles.card}>
          <View
            style={[
              styles.cardHeaderRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <Text style={styles.cardTitle}>
              {strings.sessionSummary.howIsPainTitle}
            </Text>
            <Text style={styles.painValueText}>
              <Text style={styles.painValueBold}>{painScore}</Text>/10 •{' '}
              {painSeverityLabel}
            </Text>
          </View>

          <View style={styles.painTrackRow}>
            {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(val => (
              <TouchableOpacity
                key={val}
                accessibilityRole="button"
                accessibilityLabel={`Pain level ${val}`}
                style={[
                  styles.painStepDot,
                  val <= painScore && styles.painStepDotActive,
                  val === painScore && styles.painThumb,
                ]}
                onPress={() => setPainScore(val)}
              />
            ))}
          </View>
          <View
            style={[
              styles.painLabelsRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <Text style={styles.painEndLabel}>
              {strings.sessionSummary.noPain}
            </Text>
            <Text style={styles.painEndLabel}>
              {strings.sessionSummary.severePain}
            </Text>
          </View>
        </View>

        {/* ================================================================= */}
        {/* 6. PATIENT-CONTROLLED SHARING OPTIONS (Section 4.E)                */}
        {/* ================================================================= */}
        <View style={styles.card}>
          <Text style={[styles.cardTitle, isUr && styles.textRight]}>
            {strings.sessionSummary.sharingSectionTitle}
          </Text>
          <Text style={[styles.cardSubtitle, isUr && styles.textRight]}>
            {strings.sessionSummary.sharingSectionSub}
          </Text>

          {/* Option 1: Share Original Video */}
          <TouchableOpacity
            accessibilityRole="radio"
            accessibilityState={{ checked: selectedSharingMode === 'video' }}
            style={[
              styles.shareOptionBox,
              selectedSharingMode === 'video' && styles.shareOptionBoxActive,
            ]}
            onPress={() => setSelectedSharingMode('video')}>
            <View
              style={[
                styles.radioRow,
                isRTL ? styles.rowReverse : styles.rowNormal,
              ]}>
              <View
                style={[
                  styles.radioCircle,
                  selectedSharingMode === 'video' && styles.radioCircleSelected,
                ]}
              />
              <Text style={[styles.shareOptionTitle, isUr && styles.textRight]}>
                {strings.sessionSummary.option1Title}
              </Text>
            </View>
            <Text style={[styles.shareOptionDesc, isUr && styles.textRight]}>
              {strings.sessionSummary.option1Desc}
            </Text>
          </TouchableOpacity>

          {/* Option 2: Share Detailed Report Only */}
          <TouchableOpacity
            accessibilityRole="radio"
            accessibilityState={{
              checked: selectedSharingMode === 'report-only',
            }}
            style={[
              styles.shareOptionBox,
              selectedSharingMode === 'report-only' &&
                styles.shareOptionBoxActive,
            ]}
            onPress={() => setSelectedSharingMode('report-only')}>
            <View
              style={[
                styles.radioRow,
                isRTL ? styles.rowReverse : styles.rowNormal,
              ]}>
              <View
                style={[
                  styles.radioCircle,
                  selectedSharingMode === 'report-only' &&
                    styles.radioCircleSelected,
                ]}
              />
              <Text style={[styles.shareOptionTitle, isUr && styles.textRight]}>
                {strings.sessionSummary.option2Title}
              </Text>
            </View>
            <Text style={[styles.shareOptionDesc, isUr && styles.textRight]}>
              {strings.sessionSummary.option2Desc}
            </Text>
          </TouchableOpacity>

          {/* Explicit Consent Toggle */}
          <TouchableOpacity
            accessibilityRole="checkbox"
            accessibilityState={{ checked: consentGiven }}
            style={[
              styles.consentRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}
            onPress={() => setConsentGiven(prev => !prev)}>
            <View
              style={[
                styles.checkbox,
                consentGiven && styles.checkboxChecked,
              ]}>
              {consentGiven ? (
                <Text style={styles.checkboxMark}>✓</Text>
              ) : null}
            </View>
            <Text style={[styles.consentText, isUr && styles.textRight]}>
              {strings.sessionSummary.consentCheckboxLabel}
            </Text>
          </TouchableOpacity>

          {shareStatusMessage ? (
            <Text style={styles.shareConfirmText}>{shareStatusMessage}</Text>
          ) : null}

          {shareErrorMessage ? (
            <Text style={styles.shareErrorText}>{shareErrorMessage}</Text>
          ) : null}
        </View>

        {/* Return to Dashboard / Done CTA Button */}
        <TouchableOpacity
          accessibilityRole="button"
          accessibilityLabel="Done"
          style={[
            styles.doneButton,
            submitting && styles.doneButtonDisabled,
          ]}
          disabled={submitting}
          onPress={() => void handleConfirmAndDone()}>
          <Text style={styles.doneButtonText}>
            {consentGiven
              ? strings.sessionSummary.doneButton
              : isUr
                ? 'نجی رکھیں اور مکمل کریں'
                : 'Keep Private & Done'}
          </Text>
        </TouchableOpacity>
      </ScrollView>
    </View>
  );
};

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    minHeight: 0,
    backgroundColor: RehabIQTheme.colors.background,
  },
  scrollView: {
    flex: 1,
  },
  scrollContent: {
    flexGrow: 1,
    paddingHorizontal: RehabIQTheme.spacing.xl,
    paddingBottom: 48,
  },
  rtlContainer: {},
  rowNormal: {
    flexDirection: 'row',
  },
  rowReverse: {
    flexDirection: 'row-reverse',
  },
  alignLeft: {
    alignItems: 'flex-start',
  },
  alignRight: {
    alignItems: 'flex-end',
  },
  textRight: {
    textAlign: 'right',
    writingDirection: 'rtl',
  },
  heroCompletionSection: {
    alignItems: 'center',
    paddingTop: RehabIQTheme.spacing.md,
    paddingBottom: RehabIQTheme.spacing.lg,
  },
  checkOuterHalo: {
    width: 112,
    height: 112,
    borderRadius: 56,
    backgroundColor: '#E2EFE8',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: RehabIQTheme.spacing.lg,
  },
  checkInnerCircle: {
    width: 88,
    height: 88,
    borderRadius: 44,
    backgroundColor: RehabIQTheme.colors.primary,
    alignItems: 'center',
    justifyContent: 'center',
    ...RehabIQTheme.shadows.hero,
  },
  checkIconLarge: {
    color: '#FFFFFF',
    fontSize: 40,
    fontWeight: '800',
  },
  workoutCompleteHeadline: {
    fontSize: 24,
    fontWeight: '800',
    color: RehabIQTheme.colors.textPrimary,
    textAlign: 'center',
    letterSpacing: -0.4,
    paddingHorizontal: 12,
    lineHeight: 31,
  },
  wellDoneSubtitle: {
    fontSize: 13,
    color: RehabIQTheme.colors.textSecondary,
    marginTop: 6,
    textAlign: 'center',
  },
  inlineMetaRow: {
    alignItems: 'center',
    justifyContent: 'center',
    gap: 16,
    marginTop: 12,
    marginBottom: 20,
  },
  inlineMetaItem: {
    fontSize: 12,
    fontWeight: '600',
    color: RehabIQTheme.colors.textSecondary,
  },
  centerAchievementCard: {
    width: '68%',
    minWidth: 210,
    backgroundColor: RehabIQTheme.colors.surfaceSage,
    borderRadius: RehabIQTheme.borderRadius.xl,
    paddingVertical: 22,
    paddingHorizontal: 18,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#D4E4DC',
  },
  achievementIconCircle: {
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: '#FFFFFF',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 10,
  },
  achievementIconText: {
    fontSize: 20,
    color: RehabIQTheme.colors.primary,
    fontWeight: '800',
  },
  achievementBigNumber: {
    fontSize: 34,
    fontWeight: '800',
    color: RehabIQTheme.colors.textPrimary,
  },
  achievementSubLabel: {
    fontSize: 12,
    color: RehabIQTheme.colors.textSecondary,
    textAlign: 'center',
    marginTop: 4,
  },
  achievementScorePill: {
    backgroundColor: '#FFFFFF',
    paddingHorizontal: 12,
    paddingVertical: 5,
    borderRadius: RehabIQTheme.borderRadius.pill,
    marginTop: 10,
  },
  achievementScorePillText: {
    fontSize: 11,
    fontWeight: '700',
    color: RehabIQTheme.colors.primary,
  },
  statsRow: {
    gap: 12,
    marginBottom: RehabIQTheme.spacing.md,
  },
  statCard: {
    flex: 1,
    backgroundColor: RehabIQTheme.colors.surface,
    borderRadius: RehabIQTheme.borderRadius.lg,
    padding: RehabIQTheme.spacing.lg,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
  },
  statLabel: {
    fontSize: 12,
    color: RehabIQTheme.colors.textSecondary,
    fontWeight: '500',
  },
  statValueBaseline: {
    flexDirection: 'row',
    alignItems: 'baseline',
    marginTop: 6,
  },
  statBigValue: {
    fontSize: 24,
    fontWeight: '800',
    color: RehabIQTheme.colors.textPrimary,
  },
  statSubInline: {
    fontSize: 12,
    color: RehabIQTheme.colors.textMuted,
  },
  card: {
    backgroundColor: RehabIQTheme.colors.surface,
    borderRadius: RehabIQTheme.borderRadius.xl,
    padding: RehabIQTheme.spacing.lg,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
    marginBottom: RehabIQTheme.spacing.md,
  },
  cardHeaderRow: {
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: RehabIQTheme.spacing.md,
  },
  cardTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
  },
  cardSubtitle: {
    fontSize: 12,
    color: RehabIQTheme.colors.textMuted,
    marginTop: 2,
  },
  viewAllLink: {
    fontSize: 12,
    fontWeight: '600',
    color: RehabIQTheme.colors.primary,
  },
  noFlagsText: {
    fontSize: 12,
    color: RehabIQTheme.colors.textSecondary,
    paddingVertical: 4,
  },
  flagRow: {
    alignItems: 'center',
    paddingVertical: 10,
    gap: 12,
  },
  flagRowBorder: {
    borderBottomWidth: 1,
    borderBottomColor: RehabIQTheme.colors.borderSubtle,
  },
  flagRepCircle: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: RehabIQTheme.colors.surfaceSage,
    alignItems: 'center',
    justifyContent: 'center',
  },
  flagRepText: {
    fontSize: 12,
    fontWeight: '700',
    color: RehabIQTheme.colors.primary,
  },
  flagCenter: {
    flex: 1,
  },
  flagTitle: {
    fontSize: 13,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
  },
  flagMeta: {
    fontSize: 11,
    color: RehabIQTheme.colors.textMuted,
    marginTop: 2,
  },
  severityBadge: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: RehabIQTheme.borderRadius.pill,
  },
  badgeNeedsFocus: {
    backgroundColor: RehabIQTheme.colors.warningBg,
  },
  badgeMild: {
    backgroundColor: RehabIQTheme.colors.successBg,
  },
  severityText: {
    fontSize: 11,
    fontWeight: '700',
  },
  textNeedsFocus: {
    color: RehabIQTheme.colors.warning,
  },
  textMild: {
    color: RehabIQTheme.colors.primary,
  },
  painValueText: {
    fontSize: 12,
    color: RehabIQTheme.colors.textSecondary,
  },
  painValueBold: {
    fontSize: 15,
    fontWeight: '800',
    color: RehabIQTheme.colors.primary,
  },
  painTrackRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginVertical: 10,
  },
  painStepDot: {
    flex: 1,
    height: 6,
    backgroundColor: '#E5E7EB',
    marginHorizontal: 1.5,
    borderRadius: 3,
  },
  painStepDotActive: {
    backgroundColor: RehabIQTheme.colors.primary,
  },
  painThumb: {
    height: 16,
    borderRadius: 8,
    backgroundColor: RehabIQTheme.colors.primary,
  },
  painLabelsRow: {
    justifyContent: 'space-between',
  },
  painEndLabel: {
    fontSize: 11,
    color: RehabIQTheme.colors.textMuted,
  },
  shareOptionBox: {
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.border,
    borderRadius: RehabIQTheme.borderRadius.md,
    padding: RehabIQTheme.spacing.md,
    marginTop: RehabIQTheme.spacing.sm,
  },
  shareOptionBoxActive: {
    borderColor: RehabIQTheme.colors.primary,
    backgroundColor: RehabIQTheme.colors.surfaceSage,
  },
  radioRow: {
    alignItems: 'center',
    gap: 8,
    marginBottom: 4,
  },
  radioCircle: {
    width: 16,
    height: 16,
    borderRadius: 8,
    borderWidth: 2,
    borderColor: RehabIQTheme.colors.textMuted,
  },
  radioCircleSelected: {
    borderColor: RehabIQTheme.colors.primary,
    backgroundColor: RehabIQTheme.colors.primary,
  },
  shareOptionTitle: {
    fontSize: 13,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
  },
  shareOptionDesc: {
    fontSize: 11,
    color: RehabIQTheme.colors.textSecondary,
    lineHeight: 16,
    marginTop: 2,
  },
  consentRow: {
    alignItems: 'center',
    gap: 8,
    marginTop: RehabIQTheme.spacing.md,
  },
  checkbox: {
    width: 18,
    height: 18,
    borderRadius: 4,
    borderWidth: 1.5,
    borderColor: RehabIQTheme.colors.primary,
    alignItems: 'center',
    justifyContent: 'center',
  },
  checkboxChecked: {
    backgroundColor: RehabIQTheme.colors.primary,
  },
  checkboxMark: {
    color: '#FFFFFF',
    fontSize: 12,
    fontWeight: '800',
  },
  consentText: {
    flex: 1,
    fontSize: 11,
    color: RehabIQTheme.colors.textSecondary,
  },
  shareConfirmText: {
    fontSize: 12,
    color: RehabIQTheme.colors.primary,
    fontWeight: '600',
    marginTop: 8,
  },
  shareErrorText: {
    fontSize: 12,
    color: RehabIQTheme.colors.danger,
    fontWeight: '600',
    marginTop: 8,
  },
  doneButton: {
    backgroundColor: RehabIQTheme.colors.primary,
    borderRadius: RehabIQTheme.borderRadius.lg,
    paddingVertical: 15,
    alignItems: 'center',
    marginTop: RehabIQTheme.spacing.sm,
  },
  doneButtonDisabled: {
    backgroundColor: '#9CA3AF',
  },
  doneButtonText: {
    color: '#FFFFFF',
    fontSize: 16,
    fontWeight: '700',
  },
  hiddenA11y: {
    fontSize: 1,
    height: 1,
    opacity: 0.01,
  },
});
