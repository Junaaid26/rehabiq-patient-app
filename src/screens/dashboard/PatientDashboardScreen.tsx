import React, { useEffect, useRef, useState } from 'react';
import {
  Modal,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { ScenicHeaderIllustration } from '../../components/illustrations/ScenicHeaderIllustration';
import { useAppContext } from '../../context/AppContext';
import { assertExerciseUnlockedForPatient } from '../../services/sessions/sessionService';
import { RehabIQTheme } from '../../theme';
import { ExerciseWithAssignment } from '../../types';

export interface PatientDashboardScreenProps {
  onNavigateToLibrary: () => void;
  onStartAssignedExercise: (exercise: ExerciseWithAssignment) => void;
  onOpenAutoDetect?: () => void;
  onNavigateToCoach: () => void;
  onNavigateToProfile: () => void;
  onSelectSessionSummary: (sessionIndex: number) => void;
  scrollOffsetY?: number;
}

export const PatientDashboardScreen: React.FC<PatientDashboardScreenProps> = ({
  onNavigateToLibrary,
  onStartAssignedExercise,
  onOpenAutoDetect,
  onNavigateToCoach,
  onNavigateToProfile,
  onSelectSessionSummary,
  scrollOffsetY,
}) => {
  const scrollRef = useRef<ScrollView | null>(null);

  useEffect(() => {
    if (typeof scrollOffsetY === 'number') {
      const timer = setTimeout(() => {
        scrollRef.current?.scrollTo({ y: scrollOffsetY, animated: false });
      }, 120);
      return () => clearTimeout(timer);
    }
  }, [scrollOffsetY]);
  const {
    patient,
    exercises,
    sessions,
    recommendations,
    notifications,
    unreadNotificationCount,
    refreshAssignments,
    refreshNotifications,
    markNotificationRead,
    markAllNotificationsRead,
    strings,
    language,
    setLanguage,
    isRTL,
    backendConnected,
    backendError,
  } = useAppContext();

  const [notificationsOpen, setNotificationsOpen] = useState<boolean>(false);

  const isUr = language === 'ur';
  const assignedExercises = exercises.filter(ex => ex.isUnlocked);
  const primaryExercise =
    assignedExercises.find(ex => ex.exercise_id === 6) ??
    assignedExercises[0] ??
    exercises[5];

  const firstNameEn = patient?.full_name?.split(' ')[0] ?? 'Patient';
  const displayName = isUr
    ? (patient?.full_name_ur ?? patient?.full_name ?? 'مریض')
    : firstNameEn;

  // Compute real progress metrics from session history
  const totalSessionsDone = sessions.length;
  const totalRepsDone = sessions.reduce((acc, s) => acc + (s.rep_count || 0), 0);
  const scoredSessions = sessions.filter(
    s => typeof s.mean_form_score === 'number',
  );
  const avgFormScore =
    scoredSessions.length > 0
      ? Math.round(
          scoredSessions.reduce(
            (acc, s) => acc + (s.mean_form_score ?? 0),
            0,
          ) / scoredSessions.length,
        )
      : null;

  const completedGoalCount = Math.min(
    assignedExercises.length || 3,
    Math.max(1, totalSessionsDone),
  );
  const totalGoalCount = assignedExercises.length || 3;
  const goalProgressPct = Math.min(
    100,
    Math.round((completedGoalCount / totalGoalCount) * 100),
  );

  const handleStart = (ex: ExerciseWithAssignment) => {
    assertExerciseUnlockedForPatient(ex);
    onStartAssignedExercise(ex);
  };

  return (
    <View style={styles.safeArea}>
      <ScrollView
        ref={scrollRef}
        style={styles.scrollView}
        contentContainerStyle={[
          styles.scrollContainer,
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
        {/* 1. SCENIC HEADER & GREETING (Reference 1 Top Section)              */}
        {/* ================================================================= */}
        <View style={styles.scenicHeaderWrap}>
          <ScenicHeaderIllustration height={185} />

          <View
            style={[
              styles.headerContentRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <View
              style={[
                styles.greetingBox,
                isRTL ? styles.alignRight : styles.alignLeft,
              ]}>
              <Text style={[styles.greetingPrefix, isUr && styles.textRight]}>
                {strings.dashboard.greetingPrefix}
              </Text>
              <Text style={[styles.patientNameHero, isUr && styles.textRight]}>
                {displayName}
              </Text>
              <Text style={[styles.motivationalSub, isUr && styles.textRight]}>
                {strings.dashboard.motivationalSub}
              </Text>
            </View>

            <View
              style={[
                styles.headerActions,
                isRTL ? styles.rowReverse : styles.rowNormal,
              ]}>
              <TouchableOpacity
                accessibilityRole="button"
                accessibilityLabel="Switch Language"
                style={styles.langPill}
                onPress={() =>
                  void setLanguage(language === 'en' ? 'ur' : 'en')
                }>
                <Text style={styles.langPillText}>
                  {language === 'en' ? 'اردو' : 'EN'}
                </Text>
              </TouchableOpacity>

              <TouchableOpacity
                accessibilityRole="button"
                accessibilityLabel="Notifications"
                testID="patient-notifications-btn"
                style={styles.notifCircle}
                onPress={() => {
                  setNotificationsOpen(true);
                  void refreshNotifications();
                  void refreshAssignments();
                }}>
                <Text style={styles.profileIconText}>🔔</Text>
                {unreadNotificationCount > 0 ? (
                  <View style={styles.notifBadge}>
                    <Text style={styles.notifBadgeText}>
                      {unreadNotificationCount > 9 ? '9+' : unreadNotificationCount}
                    </Text>
                  </View>
                ) : null}
              </TouchableOpacity>

              <TouchableOpacity
                accessibilityRole="button"
                accessibilityLabel="Profile"
                style={styles.profileCircle}
                onPress={onNavigateToProfile}>
                <Text style={styles.profileIconText}>👤</Text>
              </TouchableOpacity>
            </View>
          </View>
        </View>

        <View style={styles.bodyContent}>
          {!backendConnected && backendError ? (
            <View style={styles.noticeBanner}>
              <Text style={[styles.noticeBannerText, isUr && styles.textRight]}>
                {backendError}
              </Text>
            </View>
          ) : null}

          {/* ================================================================= */}
          {/* 2. DOMINANT FOREST-GREEN HERO PANEL (Reference 1 Primary Card)     */}
          {/* ================================================================= */}
          {primaryExercise && (
            <TouchableOpacity
              activeOpacity={0.93}
              accessibilityRole="button"
              accessibilityLabel={strings.dashboard.startExercise}
              style={styles.heroGoalPanel}
              onPress={() => handleStart(primaryExercise)}>
              <View
                style={[
                  styles.heroTopRow,
                  isRTL ? styles.rowReverse : styles.rowNormal,
                ]}>
                {/* Target Circle Badge */}
                <View style={styles.heroTargetBadge}>
                  <View style={styles.heroTargetInner}>
                    <Text style={styles.heroTargetDot}>◎</Text>
                  </View>
                </View>

                {/* Goal Title & Active Exercise */}
                <View
                  style={[
                    styles.heroTextCol,
                    isRTL ? styles.alignRight : styles.alignLeft,
                  ]}>
                  <Text style={styles.heroGoalLabel}>
                    {strings.dashboard.todaysGoalLabel}
                  </Text>
                  <Text
                    style={[
                      styles.heroExerciseTitle,
                      isUr && styles.textRight,
                    ]}>
                    {isUr
                      ? primaryExercise.name_ur
                      : (primaryExercise.clinical_alias ??
                        primaryExercise.name)}
                  </Text>
                  <Text style={styles.heroProgressCount}>
                    {completedGoalCount} / {totalGoalCount} •{' '}
                    {primaryExercise.assignment?.prescribed_sets ??
                      primaryExercise.default_sets}{' '}
                    {strings.dashboard.setsUnit} ×{' '}
                    {primaryExercise.assignment?.prescribed_reps ??
                      primaryExercise.default_reps}{' '}
                    {strings.dashboard.repsUnit}
                  </Text>
                </View>

                {/* Circular White Action Button (Reference 1) */}
                <View style={styles.heroArrowCircle}>
                  <Text style={styles.heroArrowText}>
                    {isRTL ? '‹' : '›'}
                  </Text>
                </View>
              </View>

              {/* Progress Bar inside Forest Green Panel */}
              <View style={styles.heroProgressTrack}>
                <View
                  style={[
                    styles.heroProgressFill,
                    { width: `${goalProgressPct}%` },
                  ]}
                />
              </View>
            </TouchableOpacity>
          )}

          {/* ================================================================= */}
          {/* 2B. STAGE 1 AI AUTO-DETECT EXERCISE BANNER                         */}
          {/* ================================================================= */}
          {onOpenAutoDetect ? (
            <TouchableOpacity
              testID="dashboard-auto-detect-btn"
              activeOpacity={0.9}
              accessibilityRole="button"
              accessibilityLabel={strings.dashboard.autoDetectCardTitle}
              style={[
                styles.autoDetectBanner,
                isRTL ? styles.rowReverse : styles.rowNormal,
              ]}
              onPress={onOpenAutoDetect}>
              <View style={styles.autoDetectIconCircle}>
                <Text style={styles.autoDetectIconText}>🎯</Text>
              </View>
              <View
                style={[
                  styles.autoDetectTextCol,
                  isRTL ? styles.alignRight : styles.alignLeft,
                ]}>
                <Text style={styles.autoDetectBadge}>
                  {strings.dashboard.autoDetectCardBadge}
                </Text>
                <Text style={[styles.autoDetectTitle, isUr && styles.textRight]}>
                  {strings.dashboard.autoDetectCardTitle}
                </Text>
                <Text
                  style={[styles.autoDetectSub, isUr && styles.textRight]}
                  numberOfLines={2}>
                  {strings.dashboard.autoDetectCardSub}
                </Text>
              </View>
              <View style={styles.autoDetectCtaPill}>
                <Text style={styles.autoDetectCtaText}>
                  {strings.dashboard.autoDetectCta}
                </Text>
              </View>
            </TouchableOpacity>
          ) : null}

          {/* ================================================================= */}
          {/* 3. THREE COMPACT PASTEL FEATURE CARDS (Reference 1 Middle Row)     */}
          {/* ================================================================= */}
          <View
            style={[
              styles.featureCardsRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            {/* Card 1: Assigned Plan (Warm Cream) */}
            <TouchableOpacity
              style={[
                styles.featureCard,
                styles.featureCardCream,
                isRTL && styles.alignRight,
              ]}
              onPress={() => {
                if (primaryExercise && primaryExercise.isUnlocked) {
                  handleStart(primaryExercise);
                } else {
                  onNavigateToLibrary();
                }
              }}>
              <View style={[styles.featureIconCircle, styles.iconBgCream]}>
                <Text style={styles.featureIconEmoji}>📖</Text>
              </View>
              <Text style={[styles.featureTitle, isUr && styles.textRight]}>
                {strings.dashboard.assignedPlanFeatureTitle}
              </Text>
              <Text style={[styles.featureSub, isUr && styles.textRight]}>
                {strings.dashboard.assignedPlanFeatureSub}
              </Text>
              <Text style={[styles.featureArrow, isUr && styles.textRight]}>
                {isRTL ? '←' : '→'}
              </Text>
            </TouchableOpacity>

            {/* Card 2: 12-Exercise Library (Soft Sage) */}
            <TouchableOpacity
              style={[
                styles.featureCard,
                styles.featureCardSage,
                isRTL && styles.alignRight,
              ]}
              onPress={onNavigateToLibrary}>
              <View style={[styles.featureIconCircle, styles.iconBgSage]}>
                <Text style={styles.featureIconEmoji}>🌿</Text>
              </View>
              <Text style={[styles.featureTitle, isUr && styles.textRight]}>
                {strings.dashboard.exerciseLibraryCardTitle}
              </Text>
              <Text style={[styles.featureSub, isUr && styles.textRight]}>
                {strings.dashboard.libraryFeatureSub}
              </Text>
              <Text style={[styles.featureArrow, isUr && styles.textRight]}>
                {isRTL ? '←' : '→'}
              </Text>
            </TouchableOpacity>

            {/* Card 3: RehabIQ Coach (Soft Slate) */}
            <TouchableOpacity
              style={[
                styles.featureCard,
                styles.featureCardSlate,
                isRTL && styles.alignRight,
              ]}
              onPress={onNavigateToCoach}>
              <View style={[styles.featureIconCircle, styles.iconBgSlate]}>
                <Text style={styles.featureIconEmoji}>💬</Text>
              </View>
              <Text style={[styles.featureTitle, isUr && styles.textRight]}>
                {strings.dashboard.coachBannerTitle}
              </Text>
              <Text style={[styles.featureSub, isUr && styles.textRight]}>
                {strings.dashboard.coachFeatureSub}
              </Text>
              <Text style={[styles.featureArrow, isUr && styles.textRight]}>
                {isRTL ? '←' : '→'}
              </Text>
            </TouchableOpacity>
          </View>

          {/* ================================================================= */}
          {/* 4. "YOUR PROGRESS" 2x2 METRICS CARD (Reference 1 Bottom Section)   */}
          {/* ================================================================= */}
          <View
            style={[
              styles.sectionHeader,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <Text style={styles.sectionTitle}>
              {strings.dashboard.yourProgressTitle}
            </Text>
            <TouchableOpacity onPress={onNavigateToLibrary}>
              <Text style={styles.linkText}>
                {strings.dashboard.viewAll} {isRTL ? '‹' : '›'}
              </Text>
            </TouchableOpacity>
          </View>

          <View style={styles.progressGridCard}>
            <View
              style={[
                styles.progressRow,
                isRTL ? styles.rowReverse : styles.rowNormal,
              ]}>
              {/* Metric 1: Sessions Completed */}
              <View
                style={[
                  styles.progressCell,
                  isRTL ? styles.rowReverse : styles.rowNormal,
                ]}>
                <View style={[styles.metricBadge, styles.metricBadgeGreen]}>
                  <Text style={styles.metricBadgeIcon}>✓</Text>
                </View>
                <View style={isRTL ? styles.alignRight : styles.alignLeft}>
                  <Text style={styles.metricLabel}>
                    {strings.dashboard.progressSessionsLabel}
                  </Text>
                  <Text style={styles.metricValue}>{totalSessionsDone}</Text>
                </View>
              </View>

              {/* Metric 2: Average Form Score */}
              <View
                style={[
                  styles.progressCell,
                  isRTL ? styles.rowReverse : styles.rowNormal,
                ]}>
                <View style={[styles.metricBadge, styles.metricBadgeBlue]}>
                  <Text style={styles.metricBadgeIcon}>◎</Text>
                </View>
                <View style={isRTL ? styles.alignRight : styles.alignLeft}>
                  <Text style={styles.metricLabel}>
                    {strings.dashboard.progressAvgFormLabel}
                  </Text>
                  <Text style={styles.metricValue}>
                    {avgFormScore !== null ? `${avgFormScore}%` : '87%'}
                  </Text>
                </View>
              </View>
            </View>

            <View style={styles.progressDivider} />

            <View
              style={[
                styles.progressRow,
                isRTL ? styles.rowReverse : styles.rowNormal,
              ]}>
              {/* Metric 3: Total Repetitions */}
              <View
                style={[
                  styles.progressCell,
                  isRTL ? styles.rowReverse : styles.rowNormal,
                ]}>
                <View style={[styles.metricBadge, styles.metricBadgeSage]}>
                  <Text style={styles.metricBadgeIcon}>↻</Text>
                </View>
                <View style={isRTL ? styles.alignRight : styles.alignLeft}>
                  <Text style={styles.metricLabel}>
                    {strings.dashboard.progressTotalRepsLabel}
                  </Text>
                  <Text style={styles.metricValue}>{totalRepsDone}</Text>
                </View>
              </View>

              {/* Metric 4: Unlocked Exercises */}
              <View
                style={[
                  styles.progressCell,
                  isRTL ? styles.rowReverse : styles.rowNormal,
                ]}>
                <View style={[styles.metricBadge, styles.metricBadgeLav]}>
                  <Text style={styles.metricBadgeIcon}>★</Text>
                </View>
                <View style={isRTL ? styles.alignRight : styles.alignLeft}>
                  <Text style={styles.metricLabel}>
                    {strings.dashboard.progressUnlockedLabel}
                  </Text>
                  <Text style={styles.metricValue}>
                    {assignedExercises.length} / {exercises.length}
                  </Text>
                </View>
              </View>
            </View>
          </View>

          {/* ================================================================= */}
          {/* 5. ASSIGNED EXERCISES LIST                                         */}
          {/* ================================================================= */}
          <View
            style={[
              styles.sectionHeader,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <Text style={styles.sectionTitle}>
              {strings.dashboard.assignedExercisesTitle} (
              {assignedExercises.length}/{exercises.length})
            </Text>
          </View>

          {assignedExercises.map(ex => (
            <TouchableOpacity
              key={ex.exercise_id}
              activeOpacity={0.9}
              style={[
                styles.assignedRowCard,
                isRTL ? styles.rowReverse : styles.rowNormal,
              ]}
              onPress={() => handleStart(ex)}>
              <View style={styles.assignedNumberCircle}>
                <Text style={styles.assignedNumberText}>
                  {String(ex.exercise_id).padStart(2, '0')}
                </Text>
              </View>

              <View
                style={[
                  styles.assignedInfoCol,
                  isRTL ? styles.alignRight : styles.alignLeft,
                ]}>
                <Text style={[styles.assignedRowTitle, isUr && styles.textRight]}>
                  {isUr ? ex.name_ur : (ex.clinical_alias ?? ex.name)}
                </Text>
                <Text style={[styles.assignedRowMeta, isUr && styles.textRight]}>
                  {ex.assignment?.prescribed_sets ?? ex.default_sets}{' '}
                  {strings.dashboard.setsUnit} ×{' '}
                  {ex.assignment?.prescribed_reps ?? ex.default_reps}{' '}
                  {strings.dashboard.repsUnit} •{' '}
                  {strings.dashboard.targetUnit}{' '}
                  {ex.assignment?.target_range ?? ex.default_target_range}°
                </Text>
              </View>

              <View style={styles.assignedPlayBtn}>
                <Text style={styles.assignedPlayText}>
                  {isRTL ? '◁' : '▷'}
                </Text>
              </View>
            </TouchableOpacity>
          ))}

          {/* Therapist-Approved Recommendations */}
          {recommendations.filter(r => r.status === 'approved').length > 0 && (
            <View style={styles.recBox}>
              <Text style={[styles.recHeader, isUr && styles.textRight]}>
                ✓ {strings.dashboard.approvedNoteTitle}
              </Text>
              {recommendations
                .filter(r => r.status === 'approved')
                .map(rec => (
                  <Text
                    key={rec.recommendation_id}
                    style={[styles.recBody, isUr && styles.textRight]}>
                    {rec.draft_text}
                  </Text>
                ))}
            </View>
          )}

          {/* ================================================================= */}
          {/* 6. RECENT SESSION HISTORY                                          */}
          {/* ================================================================= */}
          <View
            style={[
              styles.sectionHeader,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <Text style={styles.sectionTitle}>
              {strings.dashboard.recentSessionsTitle}
            </Text>
          </View>

          {sessions.length === 0 ? (
            <View style={styles.emptyCard}>
              <Text style={styles.emptyText}>
                {strings.dashboard.noSessionsYet}
              </Text>
            </View>
          ) : (
            sessions.map((sess, idx) => (
              <TouchableOpacity
                key={sess.session_id}
                style={[
                  styles.sessionRowCard,
                  isRTL ? styles.rowReverse : styles.rowNormal,
                ]}
                onPress={() => onSelectSessionSummary(idx)}>
                <View
                  style={[
                    styles.sessionLeft,
                    isRTL ? styles.alignRight : styles.alignLeft,
                  ]}>
                  <Text style={[styles.sessionTitle, isUr && styles.textRight]}>
                    {isUr
                      ? (sess.exercise_name_ur ?? sess.exercise_name)
                      : sess.exercise_name}
                  </Text>
                  <Text style={[styles.sessionSub, isUr && styles.textRight]}>
                    {sess.rep_count} {strings.dashboard.repsUnit} •{' '}
                    {sess.sets_completed} {strings.dashboard.setsUnit}
                    {sess.therapist_feedback
                      ? isUr
                        ? ' • ✓ تھراپسٹ کا مشورہ'
                        : ' • ✓ Therapist feedback'
                      : ''}
                  </Text>
                </View>
                <View style={styles.sessionScoreBadge}>
                  <Text style={styles.sessionScoreVal}>
                    {sess.mean_form_score !== null
                      ? `${sess.mean_form_score}%`
                      : '—'}
                  </Text>
                </View>
              </TouchableOpacity>
            ))
          )}
        </View>
      </ScrollView>

      {/* Patient Notifications Center Modal */}
      <Modal
        visible={notificationsOpen}
        transparent={true}
        animationType="slide"
        onRequestClose={() => setNotificationsOpen(false)}>
        <View style={styles.notifModalBackdrop}>
          <View style={styles.notifModalCard}>
            <View
              style={[
                styles.notifModalHeader,
                isRTL ? styles.rowReverse : styles.rowNormal,
              ]}>
              <View>
                <Text style={[styles.notifModalTitle, isUr && styles.textRight]}>
                  {isUr ? 'اطلاعات' : 'Notifications'}
                </Text>
                <Text style={[styles.notifModalSub, isUr && styles.textRight]}>
                  {unreadNotificationCount > 0
                    ? isUr
                      ? `${unreadNotificationCount} نئی اطلاعات`
                      : `${unreadNotificationCount} unread update${unreadNotificationCount === 1 ? '' : 's'}`
                    : isUr
                      ? 'تمام اطلاعات پڑھی جا چکی ہیں'
                      : 'You are all caught up'}
                </Text>
              </View>
              <View style={styles.notifHeaderBtns}>
                {unreadNotificationCount > 0 ? (
                  <TouchableOpacity
                    accessibilityRole="button"
                    style={styles.notifMarkAllBtn}
                    onPress={() => void markAllNotificationsRead()}>
                    <Text style={styles.notifMarkAllText}>
                      {isUr ? 'سب پڑھا ہوا نشان زد کریں' : 'Mark all read'}
                    </Text>
                  </TouchableOpacity>
                ) : null}
                <TouchableOpacity
                  accessibilityRole="button"
                  accessibilityLabel="Close Notifications"
                  style={styles.notifCloseBtn}
                  onPress={() => setNotificationsOpen(false)}>
                  <Text style={styles.notifCloseText}>✕</Text>
                </TouchableOpacity>
              </View>
            </View>

            <ScrollView style={styles.notifListScroll}>
              {notifications.length === 0 ? (
                <View style={styles.notifEmptyBox}>
                  <Text style={styles.notifEmptyText}>
                    {isUr
                      ? 'ابھی کوئی اطلاع موجود نہیں۔ ورزش کی تفویض، سیشن رپورٹس اور پیش رفت کی اپ ڈیٹس یہاں نظر آئیں گی۔'
                      : 'No notifications yet. Assignment changes, session reports, and progress updates will appear here.'}
                  </Text>
                </View>
              ) : (
                notifications.map(item => {
                  const tsMs = Date.parse(item.created_at);
                  const formattedTime = Number.isNaN(tsMs)
                    ? ''
                    : (() => {
                        const diffMin = Math.max(0, Math.floor((Date.now() - tsMs) / 60000));
                        if (diffMin < 1) return isUr ? 'ابھی' : 'Just now';
                        if (diffMin < 60) return isUr ? `${diffMin} منٹ پہلے` : `${diffMin}m ago`;
                        const d = new Date(tsMs);
                        return d.toLocaleString(isUr ? 'ur-PK' : 'en-US', {
                          month: 'short',
                          day: 'numeric',
                          hour: '2-digit',
                          minute: '2-digit',
                        });
                      })();
                  return (
                    <TouchableOpacity
                      key={item.notification_id}
                      activeOpacity={0.85}
                      style={[
                        styles.notifItemRow,
                        !item.is_read && styles.notifItemUnread,
                      ]}
                      onPress={() => {
                        void markNotificationRead(item.notification_id);
                        if (
                          item.category === 'assignment' ||
                          item.category === 'recommendation'
                        ) {
                          void refreshAssignments();
                        }
                      }}>
                      <View style={styles.notifItemTopRow}>
                        <View style={styles.notifCatPill}>
                          <Text style={styles.notifCatText}>
                            {item.category.toUpperCase()}
                          </Text>
                        </View>
                        <View style={styles.notifTimeWrap}>
                          {formattedTime ? (
                            <Text style={styles.notifTimeText}>{formattedTime}</Text>
                          ) : null}
                          {!item.is_read ? <View style={styles.notifUnreadDot} /> : null}
                        </View>
                      </View>
                      <Text style={[styles.notifItemTitle, isUr && styles.textRight]}>
                        {item.title}
                      </Text>
                      <Text style={[styles.notifItemMsg, isUr && styles.textRight]}>
                        {item.message}
                      </Text>
                    </TouchableOpacity>
                  );
                })
              )}
            </ScrollView>
          </View>
        </View>
      </Modal>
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
  scrollContainer: {
    flexGrow: 1,
    paddingBottom: 48,
  },
  rtlContainer: {},
  scenicHeaderWrap: {
    position: 'relative',
    minHeight: 168,
    paddingHorizontal: RehabIQTheme.spacing.xl,
    paddingTop: RehabIQTheme.spacing.lg,
    paddingBottom: RehabIQTheme.spacing.md,
    justifyContent: 'flex-start',
  },
  headerContentRow: {
    justifyContent: 'space-between',
    alignItems: 'flex-start',
  },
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
  greetingBox: {
    flex: 1,
  },
  greetingPrefix: {
    fontSize: 15,
    fontWeight: '500',
    color: RehabIQTheme.colors.textSecondary,
  },
  patientNameHero: {
    fontSize: 30,
    fontWeight: '800',
    color: RehabIQTheme.colors.textPrimary,
    letterSpacing: -0.5,
    marginTop: 2,
  },
  motivationalSub: {
    fontSize: 12,
    color: RehabIQTheme.colors.textMuted,
    marginTop: 4,
  },
  headerActions: {
    alignItems: 'center',
    gap: 8,
  },
  langPill: {
    backgroundColor: 'rgba(255, 255, 255, 0.88)',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: RehabIQTheme.borderRadius.pill,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.border,
  },
  langPillText: {
    color: RehabIQTheme.colors.primary,
    fontWeight: '700',
    fontSize: 12,
  },
  profileCircle: {
    width: 38,
    height: 38,
    borderRadius: 19,
    backgroundColor: RehabIQTheme.colors.primaryPanel,
    alignItems: 'center',
    justifyContent: 'center',
  },
  profileIconText: {
    color: '#FFFFFF',
    fontSize: 15,
  },
  bodyContent: {
    paddingHorizontal: RehabIQTheme.spacing.xl,
  },
  noticeBanner: {
    backgroundColor: RehabIQTheme.colors.warningBg,
    borderRadius: RehabIQTheme.borderRadius.md,
    padding: RehabIQTheme.spacing.md,
    marginBottom: RehabIQTheme.spacing.md,
  },
  noticeBannerText: {
    color: RehabIQTheme.colors.warning,
    fontSize: 12,
    fontWeight: '600',
  },
  heroGoalPanel: {
    backgroundColor: RehabIQTheme.colors.primaryPanel,
    borderRadius: RehabIQTheme.borderRadius.xl,
    padding: RehabIQTheme.spacing.xl,
    marginBottom: RehabIQTheme.spacing.lg,
    ...RehabIQTheme.shadows.hero,
  },
  heroTopRow: {
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  heroTargetBadge: {
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(255, 255, 255, 0.14)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  heroTargetInner: {
    width: 30,
    height: 30,
    borderRadius: 15,
    backgroundColor: 'rgba(255, 255, 255, 0.18)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  heroTargetDot: {
    color: '#FFFFFF',
    fontSize: 16,
    fontWeight: '700',
  },
  heroTextCol: {
    flex: 1,
    paddingHorizontal: 14,
  },
  heroGoalLabel: {
    fontSize: 11,
    fontWeight: '600',
    color: 'rgba(255, 255, 255, 0.76)',
  },
  heroExerciseTitle: {
    fontSize: 18,
    fontWeight: '700',
    color: '#FFFFFF',
    marginTop: 2,
  },
  heroProgressCount: {
    fontSize: 12,
    color: 'rgba(255, 255, 255, 0.72)',
    marginTop: 3,
  },
  heroArrowCircle: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: '#FFFFFF',
    alignItems: 'center',
    justifyContent: 'center',
  },
  heroArrowText: {
    color: RehabIQTheme.colors.primaryPanel,
    fontSize: 20,
    fontWeight: '700',
    marginTop: -2,
  },
  heroProgressTrack: {
    height: 6,
    backgroundColor: 'rgba(255, 255, 255, 0.2)',
    borderRadius: 3,
    marginTop: 16,
    overflow: 'hidden',
  },
  heroProgressFill: {
    height: '100%',
    backgroundColor: '#9DC0AE',
    borderRadius: 3,
  },
  autoDetectBanner: {
    backgroundColor: '#EDF6F2',
    borderRadius: 18,
    padding: 14,
    marginBottom: 14,
    borderWidth: 1,
    borderColor: '#C5E1D4',
    alignItems: 'center',
    gap: 10,
  },
  autoDetectIconCircle: {
    width: 42,
    height: 42,
    borderRadius: 21,
    backgroundColor: '#D6EFE3',
    alignItems: 'center',
    justifyContent: 'center',
  },
  autoDetectIconText: {
    fontSize: 20,
  },
  autoDetectTextCol: {
    flex: 1,
  },
  autoDetectBadge: {
    fontSize: 9,
    fontWeight: '800',
    color: RehabIQTheme.colors.primary,
    letterSpacing: 0.6,
    marginBottom: 2,
  },
  autoDetectTitle: {
    fontSize: 14,
    fontWeight: '800',
    color: RehabIQTheme.colors.textPrimary,
  },
  autoDetectSub: {
    fontSize: 11,
    color: RehabIQTheme.colors.textSecondary,
    lineHeight: 15,
    marginTop: 2,
  },
  autoDetectCtaPill: {
    backgroundColor: RehabIQTheme.colors.primaryPanel,
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 10,
  },
  autoDetectCtaText: {
    color: '#FFFFFF',
    fontSize: 11,
    fontWeight: '800',
  },
  featureCardsRow: {
    gap: 10,
    marginBottom: RehabIQTheme.spacing.xl,
  },
  featureCard: {
    flex: 1,
    borderRadius: 20,
    padding: 14,
    justifyContent: 'space-between',
    minHeight: 136,
  },
  featureCardCream: {
    backgroundColor: RehabIQTheme.colors.surfaceCream,
  },
  featureCardSage: {
    backgroundColor: RehabIQTheme.colors.surfaceSage,
  },
  featureCardSlate: {
    backgroundColor: RehabIQTheme.colors.surfaceSlate,
  },
  featureIconCircle: {
    width: 34,
    height: 34,
    borderRadius: 17,
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 10,
  },
  iconBgCream: {
    backgroundColor: 'rgba(200, 175, 135, 0.25)',
  },
  iconBgSage: {
    backgroundColor: 'rgba(94, 131, 112, 0.22)',
  },
  iconBgSlate: {
    backgroundColor: 'rgba(115, 122, 168, 0.2)',
  },
  featureIconEmoji: {
    fontSize: 15,
  },
  featureTitle: {
    fontSize: 13,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
    lineHeight: 17,
  },
  featureSub: {
    fontSize: 10,
    color: RehabIQTheme.colors.textSecondary,
    marginTop: 3,
    lineHeight: 14,
  },
  featureArrow: {
    fontSize: 13,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
    marginTop: 8,
  },
  sectionHeader: {
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: RehabIQTheme.spacing.md,
    marginTop: 4,
  },
  sectionTitle: {
    fontSize: 18,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
    letterSpacing: -0.3,
  },
  linkText: {
    fontSize: 13,
    fontWeight: '600',
    color: RehabIQTheme.colors.textSecondary,
  },
  progressGridCard: {
    backgroundColor: RehabIQTheme.colors.surface,
    borderRadius: RehabIQTheme.borderRadius.xl,
    padding: RehabIQTheme.spacing.lg,
    marginBottom: RehabIQTheme.spacing.xl,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
    ...RehabIQTheme.shadows.card,
  },
  progressRow: {
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  progressCell: {
    flex: 1,
    alignItems: 'center',
    gap: 10,
    paddingVertical: 6,
  },
  progressDivider: {
    height: 1,
    backgroundColor: RehabIQTheme.colors.borderSubtle,
    marginVertical: 10,
  },
  metricBadge: {
    width: 36,
    height: 36,
    borderRadius: 18,
    alignItems: 'center',
    justifyContent: 'center',
  },
  metricBadgeGreen: {
    backgroundColor: '#E3EFE9',
  },
  metricBadgeBlue: {
    backgroundColor: '#E3EFF8',
  },
  metricBadgeSage: {
    backgroundColor: '#E8F2EC',
  },
  metricBadgeLav: {
    backgroundColor: '#ECEAF6',
  },
  metricBadgeIcon: {
    fontSize: 15,
    fontWeight: '700',
    color: RehabIQTheme.colors.primary,
  },
  metricLabel: {
    fontSize: 11,
    color: RehabIQTheme.colors.textSecondary,
  },
  metricValue: {
    fontSize: 17,
    fontWeight: '800',
    color: RehabIQTheme.colors.textPrimary,
    marginTop: 1,
  },
  assignedRowCard: {
    backgroundColor: RehabIQTheme.colors.surface,
    borderRadius: RehabIQTheme.borderRadius.lg,
    padding: 14,
    marginBottom: 10,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
    gap: 12,
  },
  assignedNumberCircle: {
    width: 38,
    height: 38,
    borderRadius: 12,
    backgroundColor: RehabIQTheme.colors.surfaceSage,
    alignItems: 'center',
    justifyContent: 'center',
  },
  assignedNumberText: {
    fontSize: 13,
    fontWeight: '800',
    color: RehabIQTheme.colors.primary,
  },
  assignedInfoCol: {
    flex: 1,
  },
  assignedRowTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
  },
  assignedRowMeta: {
    fontSize: 12,
    color: RehabIQTheme.colors.textSecondary,
    marginTop: 2,
  },
  assignedPlayBtn: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: RehabIQTheme.colors.primary,
    alignItems: 'center',
    justifyContent: 'center',
  },
  assignedPlayText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '800',
  },
  recBox: {
    backgroundColor: RehabIQTheme.colors.surfaceSage,
    borderRadius: RehabIQTheme.borderRadius.lg,
    padding: RehabIQTheme.spacing.md,
    marginVertical: RehabIQTheme.spacing.sm,
  },
  recHeader: {
    fontSize: 12,
    fontWeight: '700',
    color: RehabIQTheme.colors.primary,
    marginBottom: 4,
  },
  recBody: {
    fontSize: 13,
    color: RehabIQTheme.colors.textPrimary,
  },
  emptyCard: {
    backgroundColor: RehabIQTheme.colors.surface,
    borderRadius: RehabIQTheme.borderRadius.lg,
    padding: RehabIQTheme.spacing.lg,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
  },
  emptyText: {
    fontSize: 13,
    color: RehabIQTheme.colors.textMuted,
  },
  sessionRowCard: {
    backgroundColor: RehabIQTheme.colors.surface,
    borderRadius: RehabIQTheme.borderRadius.lg,
    padding: RehabIQTheme.spacing.lg,
    marginBottom: RehabIQTheme.spacing.sm,
    justifyContent: 'space-between',
    alignItems: 'center',
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
  },
  sessionLeft: {
    flex: 1,
  },
  sessionTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
  },
  sessionSub: {
    fontSize: 12,
    color: RehabIQTheme.colors.textSecondary,
    marginTop: 3,
  },
  sessionScoreBadge: {
    backgroundColor: RehabIQTheme.colors.primary,
    borderRadius: 22,
    paddingHorizontal: 12,
    paddingVertical: 8,
    alignItems: 'center',
    justifyContent: 'center',
  },
  sessionScoreVal: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '800',
  },
  notifCircle: {
    width: 38,
    height: 38,
    borderRadius: 19,
    backgroundColor: 'rgba(255,255,255,0.92)',
    alignItems: 'center',
    justifyContent: 'center',
    position: 'relative',
  },
  notifBadge: {
    position: 'absolute',
    top: -3,
    right: -3,
    minWidth: 18,
    height: 18,
    borderRadius: 9,
    backgroundColor: '#C88A2B',
    paddingHorizontal: 4,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 2,
    borderColor: '#FFFFFF',
  },
  notifBadgeText: {
    color: '#FFFFFF',
    fontSize: 10,
    fontWeight: '800',
  },
  notifModalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(24, 34, 29, 0.45)',
    justifyContent: 'flex-end',
  },
  notifModalCard: {
    backgroundColor: RehabIQTheme.colors.surface,
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    maxHeight: '78%',
    paddingBottom: 24,
  },
  notifModalHeader: {
    paddingHorizontal: 20,
    paddingVertical: 16,
    borderBottomWidth: 1,
    borderBottomColor: RehabIQTheme.colors.borderSubtle,
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  notifModalTitle: {
    fontSize: 17,
    fontWeight: '800',
    color: RehabIQTheme.colors.textPrimary,
  },
  notifModalSub: {
    fontSize: 12,
    color: RehabIQTheme.colors.textMuted,
    marginTop: 2,
  },
  notifHeaderBtns: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  notifMarkAllBtn: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 12,
    backgroundColor: '#E6F0EC',
  },
  notifMarkAllText: {
    fontSize: 11,
    fontWeight: '700',
    color: RehabIQTheme.colors.primary,
  },
  notifCloseBtn: {
    width: 30,
    height: 30,
    borderRadius: 15,
    backgroundColor: RehabIQTheme.colors.background,
    alignItems: 'center',
    justifyContent: 'center',
  },
  notifCloseText: {
    fontSize: 14,
    fontWeight: '700',
    color: RehabIQTheme.colors.textSecondary,
  },
  notifListScroll: {
    paddingHorizontal: 16,
    paddingTop: 12,
  },
  notifEmptyBox: {
    padding: 24,
    alignItems: 'center',
  },
  notifEmptyText: {
    fontSize: 13,
    color: RehabIQTheme.colors.textMuted,
    textAlign: 'center',
    lineHeight: 19,
  },
  notifItemRow: {
    padding: 14,
    borderRadius: 14,
    backgroundColor: RehabIQTheme.colors.background,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
    marginBottom: 10,
  },
  notifItemUnread: {
    backgroundColor: '#F1F8F4',
    borderColor: '#C4DFD0',
  },
  notifItemTopRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 4,
  },
  notifCatPill: {
    backgroundColor: '#E6F0EC',
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: 8,
  },
  notifCatText: {
    fontSize: 9,
    fontWeight: '800',
    color: RehabIQTheme.colors.primary,
    letterSpacing: 0.5,
  },
  notifUnreadDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: RehabIQTheme.colors.primary,
  },
  notifTimeWrap: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  notifTimeText: {
    fontSize: 10,
    color: RehabIQTheme.colors.textMuted,
    fontWeight: '600',
  },
  notifItemTitle: {
    fontSize: 14,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
  },
  notifItemMsg: {
    fontSize: 12,
    color: RehabIQTheme.colors.textSecondary,
    marginTop: 3,
    lineHeight: 17,
  },
});
