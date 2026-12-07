import React from 'react';
import TestRenderer, { act } from 'react-test-renderer';
import { FIXED_12_EXERCISES } from '../src/constants/exercises';
import { COMMON_17_JOINTS } from '../src/constants/pose';
import { AppProvider } from '../src/context/AppContext';
import { usePoseTracking } from '../src/hooks/usePoseTracking';
import { AppNavigator } from '../src/navigation/AppNavigator';
import { LiveExerciseTrackingScreen } from '../src/screens/live-tracking/LiveExerciseTrackingScreen';
import { apiClient } from '../src/services/api/apiClient';
import { authService } from '../src/services/authentication/authService';
import {
  advanceBilateralTransition,
  createInitialBilateralWorkflowState,
  recordAcceptedBilateralRepetition,
  resolveBilateralWorkflowMode,
} from '../src/services/pose/bilateralWorkflow';
import {
  normalizeLateralitySelection,
  resolveAuthoritativeSessionLaterality,
} from '../src/services/pose/laterality';
import {
  resolveExercisesWithAssignments,
  sessionService,
} from '../src/services/sessions/sessionService';
import {
  ExerciseAssignment,
  ExerciseWithAssignment,
  Joint17Name,
  NormalizedPoseFrame,
  PrescribedLaterality,
} from '../src/types';

jest.mock('react-native-vision-camera', () => {
  const ReactLib = require('react');
  const MockCamera = (props: Record<string, unknown>) =>
    ReactLib.createElement('Camera', props, props.children);
  return {
    Camera: MockCamera,
    useCameraDevice: () => ({ id: 'mock-camera-id' }),
    useCameraFormat: () => null,
    useFrameProcessor: () => jest.fn(),
    useCameraPermission: () => ({ hasPermission: true }),
    VisionCameraProxy: {
      initFrameProcessorPlugin: jest.fn(),
    },
  };
});

jest.mock('react-native-worklets-core', () => ({
  useRunOnJS: (fn: (...args: unknown[]) => unknown) => fn,
  Worklets: {
    createRunOnJS: (fn: (...args: unknown[]) => unknown) => fn,
    defaultContext: { runAsync: jest.fn() },
  },
}));

jest.mock('react-native-safe-area-context', () => ({
  useSafeAreaInsets: () => ({ top: 47, bottom: 34, left: 0, right: 0 }),
  SafeAreaProvider: ({ children }: { children: React.ReactNode }) => children,
  SafeAreaView: ({ children }: { children: React.ReactNode }) => children,
}));

jest.mock('react-native', () => {
  const ReactLib = require('react');
  const createMockComponent = (name: string) => {
    const Comp = (props: Record<string, unknown>) =>
      ReactLib.createElement(name, props, props.children);
    Comp.displayName = name;
    return Comp;
  };
  return {
    View: createMockComponent('View'),
    Text: createMockComponent('Text'),
    TextInput: createMockComponent('TextInput'),
    TouchableOpacity: createMockComponent('TouchableOpacity'),
    ScrollView: createMockComponent('ScrollView'),
    SafeAreaView: createMockComponent('SafeAreaView'),
    KeyboardAvoidingView: createMockComponent('KeyboardAvoidingView'),
    ActivityIndicator: createMockComponent('ActivityIndicator'),
    Switch: createMockComponent('Switch'),
    StatusBar: createMockComponent('StatusBar'),
    Platform: { OS: 'ios', constants: { isTesting: true } },
    I18nManager: { isRTL: false, allowRTL: jest.fn() },
    AppState: {
      currentState: 'active',
      addEventListener: jest.fn(() => ({ remove: jest.fn() })),
    },
    BackHandler: {
      addEventListener: jest.fn(() => ({ remove: jest.fn() })),
    },
    Linking: {
      addEventListener: jest.fn(() => ({ remove: jest.fn() })),
      getInitialURL: jest.fn(() => Promise.resolve(null)),
    },
    StyleSheet: {
      create: (styles: Record<string, unknown>) => styles,
      absoluteFill: {
        position: 'absolute',
        top: 0,
        right: 0,
        bottom: 0,
        left: 0,
      },
      absoluteFillObject: {
        position: 'absolute',
        top: 0,
        right: 0,
        bottom: 0,
        left: 0,
      },
    },
  };
});

jest.mock('react-native-svg', () => {
  const ReactLib = require('react');
  const createSvgMock = (name: string) => (props: Record<string, unknown>) =>
    ReactLib.createElement(name, props, props.children);
  return {
    __esModule: true,
    default: createSvgMock('Svg'),
    Svg: createSvgMock('Svg'),
    Circle: createSvgMock('Circle'),
    Line: createSvgMock('Line'),
    Path: createSvgMock('Path'),
    G: createSvgMock('G'),
    Rect: createSvgMock('Rect'),
    Text: createSvgMock('SvgText'),
    Defs: createSvgMock('Defs'),
    LinearGradient: createSvgMock('LinearGradient'),
    Stop: createSvgMock('Stop'),
  };
});

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

function makeLegAbductionFrame(
  side: 'left' | 'right',
  abductionDeg: number,
  frameIndex: number,
  timestampMs: number,
): NormalizedPoseFrame {
  const rad = (abductionDeg * Math.PI) / 180;
  // Frontal camera view: patient's anatomical LEFT is at x=0.55..0.58, RIGHT is at x=0.42..0.45
  const lHip = { x: 0.55, y: 0.52 };
  const rHip = { x: 0.45, y: 0.52 };
  const thighLen = 0.20;
  const legLen = 0.38;

  const coords: Record<Joint17Name, [number, number]> = {
    nose: [0.5, 0.14],
    left_eye: [0.51, 0.13],
    right_eye: [0.49, 0.13],
    left_ear: [0.53, 0.14],
    right_ear: [0.47, 0.14],
    left_shoulder: [0.58, 0.26],
    right_shoulder: [0.42, 0.26],
    left_elbow: [0.62, 0.40],
    right_elbow: [0.38, 0.40],
    left_wrist: [0.64, 0.52],
    right_wrist: [0.36, 0.52],
    left_hip: [lHip.x, lHip.y],
    right_hip: [rHip.x, rHip.y],
    left_knee:
      side === 'left'
        ? [lHip.x + Math.sin(rad) * thighLen, lHip.y + Math.cos(rad) * thighLen]
        : [lHip.x, lHip.y + thighLen],
    right_knee:
      side === 'right'
        ? [rHip.x - Math.sin(rad) * thighLen, rHip.y + Math.cos(rad) * thighLen]
        : [rHip.x, rHip.y + thighLen],
    left_ankle:
      side === 'left'
        ? [lHip.x + Math.sin(rad) * legLen, lHip.y + Math.cos(rad) * legLen]
        : [lHip.x, lHip.y + legLen],
    right_ankle:
      side === 'right'
        ? [rHip.x - Math.sin(rad) * legLen, rHip.y + Math.cos(rad) * legLen]
        : [rHip.x, rHip.y + legLen],
  };

  const joints = {} as NormalizedPoseFrame['joints'];
  COMMON_17_JOINTS.forEach((name, index) => {
    const [x, y] = coords[name];
    joints[name] = {
      index,
      name,
      x,
      y,
      confidence: 0.95,
      isMissing: false,
      isInterpolated: false,
    };
  });

  return {
    personId: 'track-1',
    frameIndex,
    timestampMs,
    source: 'MediaPipe',
    joints,
    missingMask: new Array(17).fill(false),
  };
}

function buildExercise(
  exerciseId: number,
  laterality: PrescribedLaterality | null | undefined,
  sets = 2,
  reps = 1,
): ExerciseWithAssignment {
  const def = FIXED_12_EXERCISES.find(e => e.exercise_id === exerciseId)!;
  return {
    ...def,
    isUnlocked: true,
    assignment: {
      assignment_id: `assign-${exerciseId}`,
      patient_id: 'patient-ayesha-01',
      exercise_id: exerciseId,
      target_range: def.default_target_range,
      prescribed_sets: sets,
      prescribed_reps: reps,
      status: 'unlocked',
      laterality: laterality ?? null,
    },
  };
}

describe('Therapist-Driven Automatic Laterality & Bilateral Workflow', () => {
  it('1-3. automatically initializes LEFT, RIGHT, or BOTH (starting LEFT) from therapist assignment without patient prompting', () => {
    const leftRes = resolveAuthoritativeSessionLaterality(6, 'LEFT');
    expect(leftRes.isValid).toBe(true);
    expect(leftRes.normalizedLaterality).toBe('LEFT_ONLY');
    expect(leftRes.mode).toBe('LEFT_ONLY');
    expect(leftRes.initialWorkingSide).toBe('left');

    const rightRes = resolveAuthoritativeSessionLaterality(6, 'RIGHT_ONLY');
    expect(rightRes.isValid).toBe(true);
    expect(rightRes.normalizedLaterality).toBe('RIGHT_ONLY');
    expect(rightRes.mode).toBe('RIGHT_ONLY');
    expect(rightRes.initialWorkingSide).toBe('right');

    const bothRes = resolveAuthoritativeSessionLaterality(6, 'BOTH');
    expect(bothRes.isValid).toBe(true);
    expect(bothRes.normalizedLaterality).toBe('BILATERAL');
    expect(bothRes.mode).toBe('SEQUENTIAL_BILATERAL');
    expect(bothRes.initialWorkingSide).toBe('left');
  });

  it('4-6. sequential BOTH workflow completes LEFT -> announces switch -> activates RIGHT -> completes set -> next set starts LEFT', () => {
    let wf = createInitialBilateralWorkflowState({
      exerciseId: 6,
      prescribedLaterality: 'BILATERAL',
      selectedOption: 'both',
      totalSets: 2,
      targetRepsPerSide: 2,
    });
    expect(wf.mode).toBe('SEQUENTIAL_BILATERAL');
    expect(wf.activeSide).toBe('left');
    expect(wf.currentSet).toBe(1);

    // Complete 2 LEFT reps
    let res = recordAcceptedBilateralRepetition(wf, { side: 'left', formScore: 92, timestampMs: 1000 });
    expect(res.accepted).toBe(true);
    expect(res.sideTransitionTriggered).toBe(false);
    wf = res.nextState;

    res = recordAcceptedBilateralRepetition(wf, { side: 'left', formScore: 94, timestampMs: 2000, transitionCooldownMs: 2000 });
    expect(res.accepted).toBe(true);
    expect(res.sideTransitionTriggered).toBe(true);
    expect(res.announcement?.textEn).toBe('Left side completed. Now switch to your right side.');
    expect(res.nextState.phase).toBe('TRANSITION_TO_RIGHT');
    wf = res.nextState;

    // Duplicate rep during cooldown is blocked
    const dup = recordAcceptedBilateralRepetition(wf, { side: 'left', formScore: 90, timestampMs: 2500 });
    expect(dup.accepted).toBe(false);

    // Advance transition to RIGHT
    wf = advanceBilateralTransition(wf, 4100);
    expect(wf.phase).toBe('ACTIVE_RIGHT');
    expect(wf.activeSide).toBe('right');

    // Left-side rep while RIGHT is active is rejected
    const wrongSide = recordAcceptedBilateralRepetition(wf, { side: 'left', formScore: 90, timestampMs: 4500 });
    expect(wrongSide.accepted).toBe(false);
    expect(wrongSide.ignoredReason).toBe('WRONG_SIDE');

    // Complete 2 RIGHT reps -> Set 1 completed
    res = recordAcceptedBilateralRepetition(wf, { side: 'right', formScore: 91, timestampMs: 5000 });
    expect(res.accepted).toBe(true);
    expect(res.setCompletedTriggered).toBe(false);
    wf = res.nextState;

    res = recordAcceptedBilateralRepetition(wf, { side: 'right', formScore: 95, timestampMs: 6000, transitionCooldownMs: 2000 });
    expect(res.accepted).toBe(true);
    expect(res.setCompletedTriggered).toBe(true);
    expect(res.nextState.completedSets).toBe(1);
    expect(res.nextState.phase).toBe('SET_COMPLETE_TRANSITION');
    wf = res.nextState;

    // Advance to Set 2 -> starts LEFT again with reset per-set counters
    wf = advanceBilateralTransition(wf, 8500);
    expect(wf.currentSet).toBe(2);
    expect(wf.phase).toBe('ACTIVE_LEFT');
    expect(wf.activeSide).toBe('left');
    expect(wf.currentSetLeftReps).toBe(0);
    expect(wf.currentSetRightReps).toBe(0);
    expect(wf.totalLeftReps).toBe(2);
    expect(wf.totalRightReps).toBe(2);
  });

  it('7. patient cannot manually override therapist-assigned laterality', () => {
    expect(
      resolveBilateralWorkflowMode({
        exerciseId: 6,
        prescribedLaterality: 'LEFT_ONLY',
        selectedOption: 'right',
      }),
    ).toBe('LEFT_ONLY');

    expect(
      resolveBilateralWorkflowMode({
        exerciseId: 6,
        prescribedLaterality: 'RIGHT_ONLY',
        selectedOption: 'both',
      }),
    ).toBe('RIGHT_ONLY');

    expect(
      resolveBilateralWorkflowMode({
        exerciseId: 6,
        prescribedLaterality: 'BILATERAL',
        selectedOption: 'right',
      }),
    ).toBe('SEQUENTIAL_BILATERAL');
  });

  it('8. locks laterality during active session and reflects assignment changes in future sessions', async () => {
    let latestHook!: ReturnType<typeof usePoseTracking>;
    const Harness: React.FC<{ exercise: ExerciseWithAssignment }> = ({ exercise }) => {
      latestHook = usePoseTracking({
        exercise,
        poseSource: 'MediaPipe',
        language: 'en',
        sessionId: 'sess-lock-check',
        initialLockedPersonId: 'track-1',
      });
      return null;
    };

    // Start session with LEFT_ONLY -> automatically locked to left
    let renderer!: TestRenderer.ReactTestRenderer;
    await act(async () => {
      renderer = TestRenderer.create(<Harness exercise={buildExercise(6, 'LEFT_ONLY')} />);
    });
    expect(latestHook.lockedWorkingSide).toBe('left');
    expect(latestHook.bilateralWorkflow.mode).toBe('LEFT_ONLY');

    // Therapist edits assignment to RIGHT_ONLY while session is active -> active session stays locked to LEFT
    await act(async () => {
      renderer.update(<Harness exercise={buildExercise(6, 'RIGHT_ONLY')} />);
    });
    expect(latestHook.lockedWorkingSide).toBe('left');
    expect(latestHook.bilateralWorkflow.mode).toBe('LEFT_ONLY');

    await act(async () => {
      renderer.unmount();
    });

    // Future session starts with the updated RIGHT_ONLY prescription automatically
    await act(async () => {
      renderer = TestRenderer.create(<Harness exercise={buildExercise(6, 'RIGHT_ONLY')} />);
    });
    expect(latestHook.lockedWorkingSide).toBe('right');
    expect(latestHook.bilateralWorkflow.mode).toBe('RIGHT_ONLY');

    await act(async () => {
      renderer.unmount();
    });
  });

  it('9. handles missing or invalid laterality explicitly and safely without defaulting to BOTH', () => {
    const missing = resolveAuthoritativeSessionLaterality(6, null);
    expect(missing.isValid).toBe(false);
    expect(missing.errorCode).toBe('MISSING_LATERALITY');
    expect(missing.normalizedLaterality).toBeNull();
    expect(missing.initialWorkingSide).toBeNull();

    const invalid = resolveAuthoritativeSessionLaterality(6, 'SIDEWAYS');
    expect(invalid.isValid).toBe(false);
    expect(invalid.errorCode).toBe('INVALID_LATERALITY');
    expect(invalid.normalizedLaterality).toBeNull();
    expect(invalid.initialWorkingSide).toBeNull();
  });

  it('10. preserves inherently bilateral exercises (Shoulder Abduction #1, Squat #7, Lumbar Flexion #10)', () => {
    for (const exId of [1, 7, 10]) {
      const resolved = resolveAuthoritativeSessionLaterality(exId, null);
      expect(resolved.isValid).toBe(true);
      expect(resolved.isInherentlyBilateral).toBe(true);
      expect(resolved.mode).toBe('SIMULTANEOUS_BILATERAL');
      expect(resolved.initialWorkingSide).toBe('bilateral');
    }
  });

  it('auto-runs BOTH session in usePoseTracking: LEFT rep -> auto-switches to RIGHT -> counts RIGHT rep cleanly', async () => {
    let latestHook!: ReturnType<typeof usePoseTracking>;
    const Harness: React.FC = () => {
      latestHook = usePoseTracking({
        exercise: buildExercise(6, 'BILATERAL', 1, 1),
        poseSource: 'MediaPipe',
        language: 'en',
        sessionId: 'sess-e2e-both',
        initialLockedPersonId: 'track-1',
      });
      return null;
    };

    let renderer!: TestRenderer.ReactTestRenderer;
    await act(async () => {
      renderer = TestRenderer.create(<Harness />);
    });

    // Automatically initialized to LEFT without any user confirmation step
    expect(latestHook.bilateralWorkflow.mode).toBe('SEQUENTIAL_BILATERAL');
    expect(latestHook.bilateralWorkflow.activeSide).toBe('left');
    expect(latestHook.lockedWorkingSide).toBe('left');

    const feedFrames = async (
      side: 'left' | 'right',
      angles: number[],
      startTs: number,
      startIdx: number,
    ) => {
      for (let i = 0; i < angles.length; i++) {
        const ts = startTs + i * 200;
        const f = makeLegAbductionFrame(side, angles[i], startIdx + i, ts);
        const namedJoints: Record<string, { x: number; y: number; confidence: number }> = {};
        (Object.keys(f.joints) as Joint17Name[]).forEach(name => {
          namedJoints[name] = {
            x: f.joints[name].x,
            y: f.joints[name].y,
            confidence: f.joints[name].confidence,
          };
        });
        await act(async () => {
          await latestHook.ingestCameraPoseCandidates(
            [
              {
                personId: 'track-1',
                frameIndex: startIdx + i,
                boundingBox: { minX: 0.25, minY: 0.1, maxX: 0.75, maxY: 0.94 },
                centerX: 0.5,
                centerY: 0.52,
                namedJoints,
                rawLandmarks: [],
                source: 'MediaPipe',
              },
            ],
            0.82,
            0.88,
            ts,
          );
        });
      }
    };

    // 1. Complete 1 clean LEFT leg abduction rep (smooth 25-frame sine wave reaching 52°)
    const sineWave = Array.from({ length: 25 }, (_, i) =>
      Math.round(52 * Math.sin((Math.PI * i) / 24)),
    );
    await feedFrames('left', sineWave, 1000, 1);
    expect(latestHook.bilateralWorkflow.totalLeftReps).toBe(1);
    expect(latestHook.bilateralWorkflow.phase).toBe('TRANSITION_TO_RIGHT');

    // 2. Feed a smooth RIGHT leg abduction rep after 2500ms cooldown -> auto-activates RIGHT with clean reset
    await feedFrames('right', [0, 0, ...sineWave], 9500, 30);
    expect(latestHook.bilateralWorkflow.totalRightReps).toBe(1);
    expect(latestHook.bilateralWorkflow.completedSets).toBe(1);
    expect(latestHook.bilateralWorkflow.phase).toBe('SESSION_COMPLETE');

    // Verify per-side metrics recorded cleanly
    const leftMetrics = latestHook.repetitionMetrics.filter(m => m.working_side === 'left');
    const rightMetrics = latestHook.repetitionMetrics.filter(m => m.working_side === 'right');
    expect(leftMetrics.length).toBe(1);
    expect(rightMetrics.length).toBe(1);

    await act(async () => {
      renderer.unmount();
    });
  });

  it('11. normalizes BOTH / BOTH_SIDES / BILATERAL / BOTH (Bilateral) in resolveExercisesWithAssignments without defaulting null to BOTH', () => {
    expect(normalizeLateralitySelection('BOTH (Bilateral)')).toBe('BILATERAL');
    expect(normalizeLateralitySelection('BOTH_SIDES')).toBe('BILATERAL');
    expect(normalizeLateralitySelection('BOTH')).toBe('BILATERAL');
    expect(normalizeLateralitySelection('BILATERAL')).toBe('BILATERAL');
    expect(normalizeLateralitySelection(null)).toBeNull();

    const bothAssigned = resolveExercisesWithAssignments([
      {
        assignment_id: 'assign-ayesha-06',
        patient_id: 'patient-ayesha-01',
        exercise_id: 6,
        target_range: 50,
        prescribed_sets: 3,
        prescribed_reps: 12,
        status: 'unlocked',
        laterality: 'BOTH' as unknown as PrescribedLaterality,
      },
    ]);
    const legBoth = bothAssigned.find(e => e.exercise_id === 6)!;
    expect(legBoth.assignment?.laterality).toBe('BILATERAL');

    const missingAssigned = resolveExercisesWithAssignments([
      {
        assignment_id: 'assign-ayesha-06',
        patient_id: 'patient-ayesha-01',
        exercise_id: 6,
        target_range: 50,
        prescribed_sets: 3,
        prescribed_reps: 12,
        status: 'unlocked',
        laterality: null,
      },
    ]);
    const legMissing = missingAssigned.find(e => e.exercise_id === 6)!;
    expect(legMissing.assignment?.laterality).toBeNull();
  });

  it('12. LiveExerciseTrackingScreen renders LEFT, RIGHT, and BOTH immediately without manual side-selection UI', async () => {
    for (const [laterality, expectedTestId] of [
      ['BILATERAL', 'bilateral-progress-card'],
      ['LEFT_ONLY', 'active-side-info-badge'],
      ['RIGHT_ONLY', 'active-side-info-badge'],
    ] as const) {
      let tree!: TestRenderer.ReactTestRenderer;
      await act(async () => {
        tree = TestRenderer.create(
          <AppProvider>
            <LiveExerciseTrackingScreen
              exercise={buildExercise(6, laterality, 3, 12)}
              onCompleteSession={jest.fn()}
              onCancel={jest.fn()}
            />
          </AppProvider>,
        );
      });

      const missingNotices = tree.root.findAll(
        n => n.props?.testID === 'missing-laterality-notice',
      );
      expect(missingNotices.length).toBe(0);

      const activeBadges = tree.root.findAll(
        n => n.props?.testID === expectedTestId,
      );
      expect(activeBadges.length).toBeGreaterThan(0);

      await act(async () => {
        tree.unmount();
      });
    }
  });

  it('13. GO BACK button on "Therapist Side Assignment Required" modal responds immediately and navigates back in AppNavigator; updating assignment to BOTH reflects in next session without stale cache', async () => {
    // Mock authenticated patient session
    let currentAssignments: ExerciseAssignment[] = [
      {
        assignment_id: 'assign-ayesha-06',
        patient_id: 'patient-ayesha-01',
        exercise_id: 6,
        target_range: 50,
        prescribed_sets: 3,
        prescribed_reps: 12,
        status: 'unlocked',
        laterality: null, // Initially missing laterality
      },
    ];

    apiClient.setAccessToken('mock-jwt-token');
    const restoreSpy = jest
      .spyOn(authService, 'restoreValidatedSession')
      .mockResolvedValue({
        status: 'valid',
        token: 'mock-jwt-token',
        patient: {
          patient_id: 'patient-ayesha-01',
          therapist_id: 'therapist-sana-01',
          full_name: 'Ayesha Malik',
          email: 'ayesha.malik@rehabiq.pk',
          preferred_language: 'en',
        },
      });
    const fetchAssignSpy = jest
      .spyOn(sessionService, 'fetchPatientAssignments')
      .mockImplementation(async () => currentAssignments);
    const fetchSessSpy = jest
      .spyOn(sessionService, 'fetchPatientSessions')
      .mockResolvedValue([]);
    const fetchRecsSpy = jest
      .spyOn(sessionService, 'fetchApprovedRecommendations')
      .mockResolvedValue([]);

    let navTree!: TestRenderer.ReactTestRenderer;
    await act(async () => {
      navTree = TestRenderer.create(
        <AppProvider>
          <AppNavigator />
        </AppProvider>,
      );
    });

    // Wait for AppProvider's asynchronous session restoration and assignment hydration.
    await act(async () => {
      for (let i = 0; i < 20 && fetchAssignSpy.mock.calls.length === 0; i++) {
        await new Promise<void>(resolve => setTimeout(resolve, 0));
      }
      // Allow the resolved assignment data to reach AppContext and rerender Dashboard.
      await new Promise<void>(resolve => setTimeout(resolve, 0));
    });
    expect(fetchAssignSpy).toHaveBeenCalled();

    // Navigate from Dashboard -> Quick Start (+) -> CameraSetup -> LiveTracking while laterality is null
    const quickStartBtn = navTree.root.find(
      n =>
        typeof n.type === 'string' &&
        n.props?.accessibilityLabel === 'Quick Start Exercise',
    );
    await act(async () => {
      quickStartBtn.props.onPress();
    });

    // CameraSetupScreen is mounted; trigger onStartLiveTracking directly via CameraSetupScreen prop
    const cameraSetupNode = navTree.root.find(
      n => typeof n.props?.onStartLiveTracking === 'function',
    );
    await act(async () => {
      cameraSetupNode.props.onStartLiveTracking('track-1');
    });

    // Verify "Therapist Side Assignment Required — Standing hip abduction" modal is shown
    const modalNodes = navTree.root.findAll(
      n =>
        typeof n.type === 'string' &&
        n.props?.testID === 'missing-laterality-notice',
    );
    expect(modalNodes.length).toBe(1);

    const goBackBtn = navTree.root.find(
      n =>
        typeof n.type === 'string' &&
        n.props?.testID === 'missing-laterality-go-back-btn',
    );
    expect(typeof goBackBtn.props.onPress).toBe('function');

    // Tap GO BACK -> immediately closes LiveExerciseTrackingScreen and returns to Dashboard
    await act(async () => {
      goBackBtn.props.onPress();
    });

    expect(
      navTree.root.findAll(
        n =>
          typeof n.type === 'string' &&
          n.props?.testID === 'missing-laterality-notice',
      ).length,
    ).toBe(0);
    // Quick Start button is visible again on Dashboard
    expect(
      navTree.root.findAll(
        n =>
          typeof n.type === 'string' &&
          n.props?.accessibilityLabel === 'Quick Start Exercise',
      ).length,
    ).toBe(1);

    // Now Therapist updates #6 Leg Abduction to BOTH (BILATERAL) in Therapist Dashboard
    currentAssignments = [
      {
        assignment_id: 'assign-ayesha-06',
        patient_id: 'patient-ayesha-01',
        exercise_id: 6,
        target_range: 50,
        prescribed_sets: 3,
        prescribed_reps: 12,
        status: 'unlocked',
        laterality: 'BILATERAL',
      },
    ];

    // Patient starts #6 Leg Abduction again -> AppNavigator refreshes assignments & resolves live BILATERAL without stale cache
    const quickStartAgain = navTree.root.find(
      n =>
        typeof n.type === 'string' &&
        n.props?.accessibilityLabel === 'Quick Start Exercise',
    );
    await act(async () => {
      quickStartAgain.props.onPress();
    });

    const cameraSetupAgain = navTree.root.find(
      n => typeof n.props?.onStartLiveTracking === 'function',
    );
    await act(async () => {
      cameraSetupAgain.props.onStartLiveTracking('track-1');
    });

    // No missing-laterality modal! Sequential bilateral HUD starts immediately on LEFT LEG ACTIVE
    expect(
      navTree.root.findAll(
        n =>
          typeof n.type === 'string' &&
          n.props?.testID === 'missing-laterality-notice',
      ).length,
    ).toBe(0);
    const bilateralCard = navTree.root.findAll(
      n =>
        typeof n.type === 'string' &&
        n.props?.testID === 'bilateral-progress-card',
    );
    expect(bilateralCard.length).toBe(1);
    const activeSideLabel = navTree.root.find(
      n =>
        typeof n.type === 'string' &&
        n.props?.testID === 'bilateral-active-side-label',
    );
    expect(String(activeSideLabel.props.children).toUpperCase()).toContain('LEFT');

    await act(async () => {
      navTree.unmount();
    });

    restoreSpy.mockRestore();
    fetchAssignSpy.mockRestore();
    fetchSessSpy.mockRestore();
    fetchRecsSpy.mockRestore();
    apiClient.setAccessToken(null);
  });
});
