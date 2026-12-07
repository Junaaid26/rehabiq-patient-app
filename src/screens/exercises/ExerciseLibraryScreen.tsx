import React, { useEffect, useRef, useState } from 'react';
import {
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { ExerciseLibraryCard } from '../../components/exercise/ExerciseLibraryCard';
import { ExerciseDemonstrationView } from '../../components/illustrations/ExerciseDemonstrationView';
import { useAppContext } from '../../context/AppContext';
import { assertExerciseUnlockedForPatient } from '../../services/sessions/sessionService';
import { RehabIQTheme } from '../../theme';
import { ExerciseWithAssignment } from '../../types';

export interface ExerciseLibraryScreenProps {
  onBack: () => void;
  onStartExercise: (exercise: ExerciseWithAssignment) => void;
  initialFilter?: 'all' | 'unlocked' | 'locked';
  initialSelectedId?: number;
  scrollOffsetY?: number;
}

export const ExerciseLibraryScreen: React.FC<ExerciseLibraryScreenProps> = ({
  onBack,
  onStartExercise,
  initialFilter = 'all',
  initialSelectedId = 10,
  scrollOffsetY,
}) => {
  const scrollRef = useRef<ScrollView | null>(null);
  const { exercises, language, strings, isRTL } = useAppContext();
  const isUr = language === 'ur';

  useEffect(() => {
    if (typeof scrollOffsetY === 'number') {
      const timer = setTimeout(() => {
        scrollRef.current?.scrollTo({ y: scrollOffsetY, animated: false });
      }, 120);
      return () => clearTimeout(timer);
    }
  }, [scrollOffsetY]);

  const [filter, setFilter] = useState<'all' | 'unlocked' | 'locked'>(
    initialFilter,
  );
  const [selectedId, setSelectedId] = useState<number>(initialSelectedId);

  useEffect(() => {
    setFilter(initialFilter);
  }, [initialFilter]);

  useEffect(() => {
    setSelectedId(initialSelectedId);
  }, [initialSelectedId]);

  const filteredExercises = exercises.filter(ex => {
    if (filter === 'unlocked') {
      return ex.isUnlocked;
    }
    if (filter === 'locked') {
      return !ex.isUnlocked;
    }
    return true;
  });

  const selectedExercise =
    exercises.find(ex => ex.exercise_id === selectedId) ??
    filteredExercises[0] ??
    exercises[0];

  const handleStart = (ex: ExerciseWithAssignment) => {
    assertExerciseUnlockedForPatient(ex);
    onStartExercise(ex);
  };

  const firstPlaylistEx = filteredExercises[0];
  const remainingPlaylist = filteredExercises.slice(1);

  return (
    <View style={styles.safeArea}>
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
        {/* Editorial Header ("Daily Playlist / 8 Exercises") */}
        <View
          style={[
            styles.editorialHeaderRow,
            isRTL ? styles.rowReverse : styles.rowNormal,
          ]}>
          <View style={isRTL ? styles.alignRight : styles.alignLeft}>
            <Text style={[styles.editorialTitle, isUr && styles.textRight]}>
              {strings.library.screenTitle}
            </Text>
            <Text style={[styles.editorialCountSub, isUr && styles.textRight]}>
              {strings.library.editorialSubtitle}
            </Text>
          </View>

          <TouchableOpacity
            accessibilityRole="button"
            accessibilityLabel="Back"
            style={styles.backCircleBtn}
            onPress={onBack}>
            <Text style={styles.backCircleIcon}>{isRTL ? '→' : '←'}</Text>
          </TouchableOpacity>
        </View>

        {/* Filter Pills */}
        <View
          style={[
            styles.filterBar,
            isRTL ? styles.rowReverse : styles.rowNormal,
          ]}>
          <TouchableOpacity
            style={[
              styles.filterTab,
              filter === 'all' && styles.filterTabActive,
            ]}
            onPress={() => setFilter('all')}>
            <Text
              style={[
                styles.filterTabText,
                filter === 'all' && styles.filterTabTextActive,
              ]}>
              {strings.library.filterAll}
            </Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[
              styles.filterTab,
              filter === 'unlocked' && styles.filterTabActive,
            ]}
            onPress={() => {
              setFilter('unlocked');
              const firstUnlocked = exercises.find(e => e.isUnlocked);
              if (firstUnlocked) setSelectedId(firstUnlocked.exercise_id);
            }}>
            <Text
              style={[
                styles.filterTabText,
                filter === 'unlocked' && styles.filterTabTextActive,
              ]}>
              {strings.library.filterUnlocked} (
              {exercises.filter(e => e.isUnlocked).length})
            </Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[
              styles.filterTab,
              filter === 'locked' && styles.filterTabActive,
            ]}
            onPress={() => setFilter('locked')}>
            <Text
              style={[
                styles.filterTabText,
                filter === 'locked' && styles.filterTabTextActive,
              ]}>
              {strings.library.filterLocked} (
              {exercises.filter(e => !e.isUnlocked).length})
            </Text>
          </TouchableOpacity>
        </View>

        {/* First Playlist Item above Hero Card (Matches Reference 2 layout) */}
        {firstPlaylistEx && (
          <ExerciseLibraryCard
            key={firstPlaylistEx.exercise_id}
            exercise={firstPlaylistEx}
            language={language}
            isSelected={selectedExercise?.exercise_id === firstPlaylistEx.exercise_id}
            onSelectPress={ex => setSelectedId(ex.exercise_id)}
            onStartPress={handleStart}
          />
        )}

        {/* ================================================================= */}
        {/* DOMINANT CENTER HERO DEMONSTRATION CARD (Reference 2 Centerpiece)  */}
        {/* ================================================================= */}
        {selectedExercise && (
          <View style={styles.heroDemoCard}>
            {/* Realistic Human Exercise Demonstration + Curved Arc + Progress Bar */}
            <ExerciseDemonstrationView
              exerciseId={selectedExercise.exercise_id}
              variant="hero"
              isUnlocked={selectedExercise.isUnlocked}
              progressRatio={0.68}
            />

            {/* Selected Exercise Details & CTA inside Hero Card */}
            <View style={styles.heroMetaSection}>
              <View
                style={[
                  styles.heroHeaderRow,
                  isRTL ? styles.rowReverse : styles.rowNormal,
                ]}>
                <View
                  style={[
                    styles.heroTitleCol,
                    isRTL ? styles.alignRight : styles.alignLeft,
                  ]}>
                  <Text style={styles.heroDomainTag}>
                    #{String(selectedExercise.exercise_id).padStart(2, '0')} •{' '}
                    {selectedExercise.target_area}
                  </Text>
                  <Text
                    style={[
                      styles.heroExerciseName,
                      isUr && styles.textRight,
                    ]}>
                    {isUr
                      ? selectedExercise.name_ur
                      : (selectedExercise.clinical_alias ??
                        selectedExercise.name)}
                  </Text>
                </View>

                <View
                  style={[
                    styles.heroStatusPill,
                    selectedExercise.isUnlocked
                      ? styles.heroStatusUnlocked
                      : styles.heroStatusLocked,
                  ]}>
                  <Text
                    style={[
                      styles.heroStatusText,
                      selectedExercise.isUnlocked
                        ? styles.heroStatusTextUnlocked
                        : styles.heroStatusTextLocked,
                    ]}>
                    {selectedExercise.isUnlocked
                      ? strings.library.unlockedBadge
                      : strings.library.lockedBadge}
                  </Text>
                </View>
              </View>

              <Text
                style={[styles.heroInstructionText, isUr && styles.textRight]}>
                {isUr
                  ? selectedExercise.instructions_ur
                  : selectedExercise.instructions_en}
              </Text>

              <View
                style={[
                  styles.heroSpecsRow,
                  isRTL ? styles.rowReverse : styles.rowNormal,
                ]}>
                <View style={styles.heroSpecPill}>
                  <Text style={styles.heroSpecLabel}>
                    {strings.library.targetRangeLabel}
                  </Text>
                  <Text style={styles.heroSpecVal}>
                    {selectedExercise.assignment?.target_range ??
                      selectedExercise.default_target_range}
                    °
                  </Text>
                </View>
                <View style={styles.heroSpecPill}>
                  <Text style={styles.heroSpecLabel}>
                    {strings.library.prescriptionLabel}
                  </Text>
                  <Text style={styles.heroSpecVal}>
                    {selectedExercise.assignment?.prescribed_sets ??
                      selectedExercise.default_sets}{' '}
                    ×{' '}
                    {selectedExercise.assignment?.prescribed_reps ??
                      selectedExercise.default_reps}
                  </Text>
                </View>
                <View style={styles.heroSpecPill}>
                  <Text style={styles.heroSpecLabel}>
                    {strings.library.cameraViewLabel}
                  </Text>
                  <Text style={styles.heroSpecVal}>
                    {selectedExercise.capture_view}
                  </Text>
                </View>
              </View>

              {selectedExercise.isUnlocked ? (
                <TouchableOpacity
                  accessibilityRole="button"
                  accessibilityLabel={`Start ${selectedExercise.name}`}
                  style={styles.heroStartCta}
                  onPress={() => handleStart(selectedExercise)}>
                  <Text style={styles.heroStartCtaText}>
                    ▷ {strings.library.startSelectedCta}
                  </Text>
                </TouchableOpacity>
              ) : (
                <View style={styles.heroLockedNoticeBox}>
                  <Text
                    style={[
                      styles.heroLockedNoticeText,
                      isUr && styles.textRight,
                    ]}>
                    🔒 {strings.library.lockedNotice}
                  </Text>
                </View>
              )}
            </View>
          </View>
        )}

        {/* Remaining Playlist Exercises below Hero Card (Reference 2) */}
        {remainingPlaylist.map(ex => (
          <ExerciseLibraryCard
            key={ex.exercise_id}
            exercise={ex}
            language={language}
            isSelected={selectedExercise?.exercise_id === ex.exercise_id}
            onSelectPress={item => setSelectedId(item.exercise_id)}
            onStartPress={handleStart}
          />
        ))}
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
    paddingTop: RehabIQTheme.spacing.lg,
    paddingBottom: 48,
  },
  rtlContainer: {},
  editorialHeaderRow: {
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: RehabIQTheme.spacing.md,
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
  editorialTitle: {
    fontSize: 30,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
    letterSpacing: -0.5,
  },
  editorialCountSub: {
    fontSize: 13,
    color: RehabIQTheme.colors.textSecondary,
    marginTop: 4,
    fontWeight: '500',
  },
  backCircleBtn: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: RehabIQTheme.colors.surface,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.border,
  },
  backCircleIcon: {
    fontSize: 16,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
  },
  filterBar: {
    gap: 8,
    marginBottom: RehabIQTheme.spacing.md,
  },
  filterTab: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: RehabIQTheme.borderRadius.pill,
    backgroundColor: RehabIQTheme.colors.surface,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
  },
  filterTabActive: {
    backgroundColor: RehabIQTheme.colors.primary,
    borderColor: RehabIQTheme.colors.primary,
  },
  filterTabText: {
    fontSize: 12,
    fontWeight: '600',
    color: RehabIQTheme.colors.textSecondary,
  },
  filterTabTextActive: {
    color: '#FFFFFF',
  },
  heroDemoCard: {
    backgroundColor: RehabIQTheme.colors.surface,
    borderRadius: RehabIQTheme.borderRadius.xl,
    padding: RehabIQTheme.spacing.lg,
    marginVertical: RehabIQTheme.spacing.md,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
    ...RehabIQTheme.shadows.hero,
  },
  heroMetaSection: {
    paddingTop: RehabIQTheme.spacing.md,
  },
  heroHeaderRow: {
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    gap: 8,
  },
  heroTitleCol: {
    flex: 1,
  },
  heroDomainTag: {
    fontSize: 11,
    fontWeight: '700',
    color: RehabIQTheme.colors.sage,
    textTransform: 'uppercase',
    letterSpacing: 0.5,
  },
  heroExerciseName: {
    fontSize: 20,
    fontWeight: '800',
    color: RehabIQTheme.colors.textPrimary,
    marginTop: 2,
  },
  heroStatusPill: {
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: RehabIQTheme.borderRadius.pill,
  },
  heroStatusUnlocked: {
    backgroundColor: RehabIQTheme.colors.surfaceSage,
  },
  heroStatusLocked: {
    backgroundColor: RehabIQTheme.colors.surfaceMuted,
  },
  heroStatusText: {
    fontSize: 11,
    fontWeight: '700',
  },
  heroStatusTextUnlocked: {
    color: RehabIQTheme.colors.primary,
  },
  heroStatusTextLocked: {
    color: RehabIQTheme.colors.textMuted,
  },
  heroInstructionText: {
    fontSize: 13,
    color: RehabIQTheme.colors.textSecondary,
    marginTop: 8,
    lineHeight: 19,
  },
  heroSpecsRow: {
    gap: 8,
    marginTop: 12,
    marginBottom: 14,
  },
  heroSpecPill: {
    flex: 1,
    backgroundColor: RehabIQTheme.colors.background,
    borderRadius: RehabIQTheme.borderRadius.md,
    paddingVertical: 8,
    paddingHorizontal: 10,
    alignItems: 'center',
  },
  heroSpecLabel: {
    fontSize: 10,
    fontWeight: '600',
    color: RehabIQTheme.colors.textMuted,
  },
  heroSpecVal: {
    fontSize: 13,
    fontWeight: '800',
    color: RehabIQTheme.colors.textPrimary,
    marginTop: 2,
  },
  heroStartCta: {
    backgroundColor: RehabIQTheme.colors.primary,
    borderRadius: RehabIQTheme.borderRadius.lg,
    paddingVertical: 14,
    alignItems: 'center',
  },
  heroStartCtaText: {
    color: '#FFFFFF',
    fontSize: 15,
    fontWeight: '700',
  },
  heroLockedNoticeBox: {
    backgroundColor: RehabIQTheme.colors.background,
    borderRadius: RehabIQTheme.borderRadius.md,
    paddingVertical: 10,
    paddingHorizontal: 12,
  },
  heroLockedNoticeText: {
    fontSize: 12,
    color: RehabIQTheme.colors.textSecondary,
    fontWeight: '500',
  },
});
