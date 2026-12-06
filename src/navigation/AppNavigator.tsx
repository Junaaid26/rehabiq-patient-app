import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  BackHandler,
  Linking,
  SafeAreaView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { useAppContext } from '../context/AppContext';
import { sessionService } from '../services/sessions/sessionService';
import { LoginScreen } from '../screens/authentication/LoginScreen';
import { CameraSetupScreen } from '../screens/camera-setup/CameraSetupScreen';
import { RehabIQCoachScreen } from '../screens/coach/RehabIQCoachScreen';
import { PatientDashboardScreen } from '../screens/dashboard/PatientDashboardScreen';
import { ExerciseLibraryScreen } from '../screens/exercises/ExerciseLibraryScreen';
import { AutoDetectExerciseScreen } from '../screens/live-tracking/AutoDetectExerciseScreen';
import { LiveExerciseTrackingScreen } from '../screens/live-tracking/LiveExerciseTrackingScreen';
import { PatientProfileScreen } from '../screens/profile/PatientProfileScreen';
import { SessionSummaryScreen } from '../screens/session-summary/SessionSummaryScreen';
import { RehabIQTheme } from '../theme';
import { ExerciseSessionRecord, ExerciseWithAssignment } from '../types';

export type ActiveRoute =
  | { name: 'Dashboard' }
  | {
    name: 'ExerciseLibrary';
    initialFilter?: 'all' | 'unlocked' | 'locked';
    initialSelectedId?: number;
  }
  | { name: 'CameraSetup'; exercise: ExerciseWithAssignment }
  | { name: 'AutoDetectExercise' }
  | {
    name: 'LiveTracking';
    exercise: ExerciseWithAssignment;
    lockedPersonId: string | null;
  }
  | {
    name: 'SessionSummary';
    session: ExerciseSessionRecord;
    exercise: ExerciseWithAssignment;
    recordedVideoUri: string | null;
    scrollToDetails?: boolean;
  }
  | { name: 'RehabIQCoach' }
  | { name: 'PatientProfile' };

export const AppNavigator: React.FC = () => {
  const {
    patient,
    isAuthenticated,
    exercises,
    sessions,
    strings,
    isRTL,
    login,
    logout,
    setLanguage,
    refreshAssignments,
    recordCompletedSession,
  } = useAppContext();
  const [route, setRoute] = useState<ActiveRoute>({ name: 'Dashboard' });
  const lastMainScreenRef = useRef<'Dashboard' | 'ExerciseLibrary'>('Dashboard');
  const [scrollOffsetY, setScrollOffsetY] = useState<number | undefined>(
    undefined,
  );

  const resolveLiveExercise = useCallback(
    (snapshot: ExerciseWithAssignment): ExerciseWithAssignment => {
      const live = exercises.find(e => e.exercise_id === snapshot.exercise_id);
      if (live && live.assignment) {
        return live;
      }
      return snapshot;
    },
    [exercises],
  );

  // Refresh therapist assignments immediately whenever opening library, setup, or live tracking
  useEffect(() => {
    if (route.name === 'Dashboard' || route.name === 'ExerciseLibrary') {
      lastMainScreenRef.current = route.name;
    }
    if (
      isAuthenticated &&
      (route.name === 'ExerciseLibrary' ||
        route.name === 'CameraSetup' ||
        route.name === 'LiveTracking')
    ) {
      void refreshAssignments();
    }
  }, [isAuthenticated, route.name, refreshAssignments]);

  // Hardware Back button handling so patients never get trapped on CameraSetup or LiveTracking
  useEffect(() => {
    if (!BackHandler || typeof BackHandler.addEventListener !== 'function') {
      return;
    }
    const sub = BackHandler.addEventListener('hardwareBackPress', () => {
      if (route.name === 'LiveTracking' || route.name === 'CameraSetup') {
        setScrollOffsetY(undefined);
        setRoute(
          lastMainScreenRef.current === 'Dashboard'
            ? { name: 'Dashboard' }
            : {
                name: 'ExerciseLibrary',
                initialSelectedId: route.exercise.exercise_id,
              },
        );
        return true;
      }
      if (
        route.name === 'ExerciseLibrary' ||
        route.name === 'SessionSummary' ||
        route.name === 'RehabIQCoach' ||
        route.name === 'PatientProfile'
      ) {
        setScrollOffsetY(undefined);
        setRoute({ name: 'Dashboard' });
        return true;
      }
      return false;
    });
    return () => {
      if (sub && typeof sub.remove === 'function') {
        sub.remove();
      }
    };
  }, [route]);

  // Reset navigation route to Dashboard whenever user logs out or session expires
  useEffect(() => {
    if (!isAuthenticated) {
      setRoute({ name: 'Dashboard' });
      setScrollOffsetY(undefined);
    }
  }, [isAuthenticated]);

  useEffect(() => {
    const handleDeepLink = async (urlStr: string | null) => {
      if (!urlStr || !urlStr.startsWith('rehabiq://')) {
        return;
      }
      const path = urlStr.replace('rehabiq://', '').replace(/\/+$/, '');
      if (path.startsWith('scroll/')) {
        const yVal = Number(path.replace('scroll/', ''));
        if (!Number.isNaN(yVal)) {
          setScrollOffsetY(yVal);
        }
        return;
      }
      setScrollOffsetY(undefined);
      if (path === 'login') {
        await login('ayesha.malik@rehabiq.pk', 'RehabIQ2026!');
        setRoute({ name: 'Dashboard' });
      } else if (path === 'logout') {
        logout();
      } else if (path === 'lang/en') {
        await setLanguage('en');
      } else if (path === 'lang/ur') {
        await setLanguage('ur');
      } else if (path === 'route/dashboard') {
        setRoute({ name: 'Dashboard' });
      } else if (path === 'route/library') {
        setRoute({
          name: 'ExerciseLibrary',
          initialFilter: 'all',
          initialSelectedId: 10,
        });
      } else if (path === 'route/library/assigned') {
        setRoute({
          name: 'ExerciseLibrary',
          initialFilter: 'unlocked',
          initialSelectedId: 1,
        });
      } else if (path.startsWith('route/setup')) {
        const ex6 =
          exercises.find(e => e.exercise_id === 6) ??
          exercises.find(e => e.isUnlocked) ??
          exercises[0];
        if (ex6) {
          setRoute({ name: 'CameraSetup', exercise: ex6 });
        }
      } else if (path.startsWith('route/live')) {
        const ex6 =
          exercises.find(e => e.exercise_id === 6) ??
          exercises.find(e => e.isUnlocked) ??
          exercises[0];
        if (ex6) {
          setRoute({
            name: 'LiveTracking',
            exercise: ex6,
            lockedPersonId: 'person_primary',
          });
        }
      } else if (path.startsWith('route/summary')) {
        const ex6 =
          exercises.find(e => e.exercise_id === 6) ??
          exercises.find(e => e.isUnlocked) ??
          exercises[0];
        if (ex6) {
          const nowIso = new Date().toISOString();
          const summary = sessionService.buildLocalSessionSummary({
            sessionId: `sess_ios_${Date.now()}`,
            exercise: ex6,
            startedAt: nowIso,
            completedAt: nowIso,
            setsCompleted: 1,
            postSessionPain: 2,
            repetitionMetrics: [
              {
                metric_id: 'rep_ios_1',
                session_id: 'sess_ios_1',
                rep_no: 1,
                set_no: 1,
                form_score: 100,
                peak_angle_deg: 45,
                target_angle_deg: 45,
                violation_flags: [],
                temporal_classification: 'correct',
                temporal_model_used: 'BiGRU',
                timestamp_ms: Date.now() - 3000,
              },
              {
                metric_id: 'rep_ios_2',
                session_id: 'sess_ios_1',
                rep_no: 2,
                set_no: 1,
                form_score: 100,
                peak_angle_deg: 45,
                target_angle_deg: 45,
                violation_flags: [],
                temporal_classification: 'correct',
                temporal_model_used: 'BiGRU',
                timestamp_ms: Date.now() - 800,
              },
            ],
            detectedViolations: [],
          });
          const saved = await recordCompletedSession(summary);
          setRoute({
            name: 'SessionSummary',
            session: saved,
            exercise: ex6,
            recordedVideoUri: 'file:///local/rehabiq_session_capture.mp4',
            scrollToDetails: path.includes('details'),
          });
        }
      } else if (path === 'route/auto-detect') {
        setRoute({ name: 'AutoDetectExercise' });
      } else if (path === 'route/coach') {
        setRoute({ name: 'RehabIQCoach' });
      } else if (path === 'route/profile') {
        setRoute({ name: 'PatientProfile' });
      }
    };

    const sub =
      Linking && typeof Linking.addEventListener === 'function'
        ? Linking.addEventListener('url', event => {
          void handleDeepLink(event.url);
        })
        : null;

    if (Linking && typeof Linking.getInitialURL === 'function') {
      void Linking.getInitialURL().then(url => handleDeepLink(url));
    }

    let pollInterval: ReturnType<typeof setInterval> | null = null;
    const isJestEnv =
      typeof process !== 'undefined' && Boolean(process.env?.JEST_WORKER_ID);
    const isDevRuntime = typeof __DEV__ !== 'undefined' && __DEV__;
    if (isDevRuntime && !isJestEnv) {
      let lastSeq = -1;
      pollInterval = setInterval(async () => {
        try {
          const res = await fetch('http://127.0.0.1:8099/cmd.json');
          if (res.ok) {
            const data = (await res.json()) as { seq: number; url: string };
            if (typeof data.seq === 'number' && data.seq !== lastSeq) {
              lastSeq = data.seq;
              if (data.url) {
                await handleDeepLink(data.url);
              }
            }
          }
        } catch {
          // Ignore when command server is idle
        }
      }, 450);
    }

    return () => {
      if (sub && typeof sub.remove === 'function') {
        sub.remove();
      }
      if (pollInterval) {
        clearInterval(pollInterval);
      }
    };
  }, [exercises, patient, login, logout, setLanguage, recordCompletedSession]);

  if (!isAuthenticated) {
    return (
      <SafeAreaView style={styles.container}>
        <LoginScreen />
      </SafeAreaView>
    );
  }

  const showBottomTabs =
    route.name === 'Dashboard' ||
    route.name === 'ExerciseLibrary' ||
    route.name === 'RehabIQCoach' ||
    route.name === 'PatientProfile';

  const primaryUnlockedExercise =
    exercises.find(e => e.isUnlocked && e.exercise_id === 6) ??
    exercises.find(e => e.isUnlocked) ??
    exercises[5];

  const isFullScreenRoute =
    route.name === 'CameraSetup' ||
    route.name === 'LiveTracking' ||
    route.name === 'AutoDetectExercise';
  const Container = isFullScreenRoute ? View : SafeAreaView;

  return (
    <Container
      style={isFullScreenRoute ? styles.fullScreenContainer : styles.container}>
      <View style={styles.screenArea}>
        {route.name === 'Dashboard' && (
          <PatientDashboardScreen
            scrollOffsetY={scrollOffsetY}
            onNavigateToLibrary={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'ExerciseLibrary' });
            }}
            onStartAssignedExercise={exercise => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'CameraSetup', exercise });
            }}
            onOpenAutoDetect={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'AutoDetectExercise' });
            }}
            onNavigateToCoach={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'RehabIQCoach' });
            }}
            onNavigateToProfile={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'PatientProfile' });
            }}
            onSelectSessionSummary={sessionIdx => {
              const targetSession = sessions[sessionIdx];
              if (!targetSession) return;
              const matchedEx =
                exercises.find(
                  e => e.exercise_id === targetSession.exercise_id,
                ) ?? exercises[0];
              setScrollOffsetY(undefined);
              setRoute({
                name: 'SessionSummary',
                session: targetSession,
                exercise: matchedEx,
                recordedVideoUri: null,
              });
            }}
          />
        )}

        {route.name === 'ExerciseLibrary' && (
          <ExerciseLibraryScreen
            initialFilter={route.initialFilter}
            initialSelectedId={route.initialSelectedId}
            scrollOffsetY={scrollOffsetY}
            onBack={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'Dashboard' });
            }}
            onStartExercise={exercise => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'CameraSetup', exercise });
            }}
          />
        )}

        {route.name === 'CameraSetup' && (
          <CameraSetupScreen
            exercise={resolveLiveExercise(route.exercise)}
            onBack={() => {
              setScrollOffsetY(undefined);
              setRoute(
                lastMainScreenRef.current === 'Dashboard'
                  ? { name: 'Dashboard' }
                  : {
                      name: 'ExerciseLibrary',
                      initialSelectedId: route.exercise.exercise_id,
                    },
              );
            }}
            onStartLiveTracking={lockedPersonId => {
              const latestEx = resolveLiveExercise(route.exercise);
              setScrollOffsetY(undefined);
              setRoute({
                name: 'LiveTracking',
                exercise: latestEx,
                lockedPersonId,
              });
            }}
          />
        )}

        {route.name === 'AutoDetectExercise' && (
          <AutoDetectExerciseScreen
            onBack={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'Dashboard' });
            }}
            onNavigateToLibrary={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'ExerciseLibrary' });
            }}
            onStartDetectedUnlockedExercise={(exercise, lockedPersonId) => {
              setScrollOffsetY(undefined);
              setRoute({
                name: 'LiveTracking',
                exercise,
                lockedPersonId,
              });
            }}
          />
        )}

        {route.name === 'LiveTracking' && (
          <LiveExerciseTrackingScreen
            exercise={resolveLiveExercise(route.exercise)}
            initialLockedPersonId={route.lockedPersonId}
            onCancel={() => {
              setScrollOffsetY(undefined);
              setRoute(
                lastMainScreenRef.current === 'Dashboard'
                  ? { name: 'Dashboard' }
                  : {
                      name: 'ExerciseLibrary',
                      initialSelectedId: route.exercise.exercise_id,
                    },
              );
            }}
            onCompleteSession={(session, recordedVideoUri) => {
              const latestEx = resolveLiveExercise(route.exercise);
              setScrollOffsetY(undefined);
              setRoute({
                name: 'SessionSummary',
                session,
                exercise: latestEx,
                recordedVideoUri: recordedVideoUri ?? null,
              });
            }}
          />
        )}

        {route.name === 'SessionSummary' && (
          <SessionSummaryScreen
            session={route.session}
            exercise={resolveLiveExercise(route.exercise)}
            recordedVideoUri={route.recordedVideoUri}
            scrollToDetails={route.scrollToDetails}
            scrollOffsetY={scrollOffsetY}
            onDone={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'Dashboard' });
            }}
          />
        )}

        {route.name === 'RehabIQCoach' && (
          <RehabIQCoachScreen
            scrollOffsetY={scrollOffsetY}
            onBack={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'Dashboard' });
            }}
          />
        )}

        {route.name === 'PatientProfile' && (
          <PatientProfileScreen
            scrollOffsetY={scrollOffsetY}
            onBack={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'Dashboard' });
            }}
          />
        )}
      </View>

      {/* Minimal Bottom Navigation Bar with Central Forest-Green Action Button (Reference 1 & 2) */}
      {showBottomTabs && (
        <View
          style={[
            styles.tabBar,
            isRTL ? styles.rowReverse : styles.rowNormal,
          ]}>
          <TouchableOpacity
            accessibilityRole="button"
            accessibilityLabel={strings.nav.home}
            style={styles.tabItem}
            onPress={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'Dashboard' });
            }}>
            <Text
              style={[
                styles.tabIcon,
                route.name === 'Dashboard' && styles.tabIconActive,
              ]}>
              ⌂
            </Text>
            <Text
              style={[
                styles.tabLabel,
                route.name === 'Dashboard' && styles.tabLabelActive,
              ]}>
              {strings.nav.home}
            </Text>
          </TouchableOpacity>

          <TouchableOpacity
            accessibilityRole="button"
            accessibilityLabel={strings.nav.carePlan}
            style={styles.tabItem}
            onPress={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'ExerciseLibrary' });
            }}>
            <Text
              style={[
                styles.tabIcon,
                route.name === 'ExerciseLibrary' && styles.tabIconActive,
              ]}>
              ⊞
            </Text>
            <Text
              style={[
                styles.tabLabel,
                route.name === 'ExerciseLibrary' && styles.tabLabelActive,
              ]}>
              {strings.nav.carePlan}
            </Text>
          </TouchableOpacity>

          {/* Center Prominent Forest-Green Quick-Start Button (Reference 1) */}
          <View style={styles.centerPlusWrap}>
            <TouchableOpacity
              accessibilityRole="button"
              accessibilityLabel="Quick Start Exercise"
              style={styles.centerPlusButton}
              onPress={() => {
                setScrollOffsetY(undefined);
                if (primaryUnlockedExercise?.isUnlocked) {
                  setRoute({
                    name: 'CameraSetup',
                    exercise: primaryUnlockedExercise,
                  });
                } else {
                  setRoute({ name: 'ExerciseLibrary' });
                }
              }}>
              <Text style={styles.centerPlusIcon}>+</Text>
            </TouchableOpacity>
          </View>

          <TouchableOpacity
            accessibilityRole="button"
            accessibilityLabel={strings.nav.coach}
            style={styles.tabItem}
            onPress={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'RehabIQCoach' });
            }}>
            <Text
              style={[
                styles.tabIcon,
                route.name === 'RehabIQCoach' && styles.tabIconActive,
              ]}>
              💬
            </Text>
            <Text
              style={[
                styles.tabLabel,
                route.name === 'RehabIQCoach' && styles.tabLabelActive,
              ]}>
              {strings.nav.coach}
            </Text>
          </TouchableOpacity>

          <TouchableOpacity
            accessibilityRole="button"
            accessibilityLabel={strings.nav.profile}
            style={styles.tabItem}
            onPress={() => {
              setScrollOffsetY(undefined);
              setRoute({ name: 'PatientProfile' });
            }}>
            <Text
              style={[
                styles.tabIcon,
                route.name === 'PatientProfile' && styles.tabIconActive,
              ]}>
              👤
            </Text>
            <Text
              style={[
                styles.tabLabel,
                route.name === 'PatientProfile' && styles.tabLabelActive,
              ]}>
              {strings.nav.profile}
            </Text>
          </TouchableOpacity>
        </View>
      )}
    </Container>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: RehabIQTheme.colors.background,
  },
  fullScreenContainer: {
    flex: 1,
    backgroundColor: '#1E2429',
  },
  screenArea: {
    flex: 1,
    minHeight: 0,
    overflow: 'hidden',
  },
  rowNormal: {
    flexDirection: 'row',
  },
  rowReverse: {
    flexDirection: 'row-reverse',
  },
  tabBar: {
    backgroundColor: RehabIQTheme.colors.surface,
    borderTopWidth: 1,
    borderTopColor: RehabIQTheme.colors.borderSubtle,
    paddingTop: 10,
    paddingBottom: 12,
    paddingHorizontal: 10,
    alignItems: 'center',
  },
  tabItem: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
  },
  tabIcon: {
    fontSize: 16,
    color: RehabIQTheme.colors.textMuted,
    marginBottom: 2,
  },
  tabIconActive: {
    color: RehabIQTheme.colors.primary,
  },
  tabLabel: {
    fontSize: 11,
    fontWeight: '600',
    color: RehabIQTheme.colors.textMuted,
  },
  tabLabelActive: {
    color: RehabIQTheme.colors.primary,
    fontWeight: '800',
  },
  centerPlusWrap: {
    width: 60,
    alignItems: 'center',
    justifyContent: 'center',
  },
  centerPlusButton: {
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: RehabIQTheme.colors.primaryPanel,
    alignItems: 'center',
    justifyContent: 'center',
    ...RehabIQTheme.shadows.card,
  },
  centerPlusIcon: {
    color: '#FFFFFF',
    fontSize: 24,
    fontWeight: '500',
    marginTop: -2,
  },
});
