import React from 'react';
import TestRenderer, { act } from 'react-test-renderer';
import { COMMON_17_JOINTS } from '../src/constants/pose';
import { SUPPORTED_EXERCISES } from '../src/constants/exercises';
import { forwardLungeProtocol } from '../src/data/exerciseProtocols';
import { usePoseTracking } from '../src/hooks/usePoseTracking';
import { computeRehab246AngleOverlayGeometry } from '../src/services/ai/rehab246Evaluation';
import { analyzeForwardLungeFrame } from '../src/services/exerciseAnalysis/forwardLungeAnalyzer';
import {
  advanceBilateralTransition,
  createInitialBilateralWorkflowState,
  resolveTargetRepsPerSide,
} from '../src/services/pose/bilateralWorkflow';
import {
  createInitialRuleEngineState,
  processFrameWithRuleEngine,
} from '../src/services/pose/ruleEngine';
import { sessionService } from '../src/services/sessions/sessionService';
import {
  CaptureQualityStatus,
  ExerciseWithAssignment,
  Joint17Name,
  NormalizedPoseFrame,
  PrescribedLaterality,
} from '../src/types';
import { calculateJointAngleDeg } from '../src/utils/geometry';

jest.mock('../src/services/speech/azureSpeechService', () => ({
  azureSpeechService: {
    speakCue: jest.fn(() => Promise.resolve()),
    stopSpeech: jest.fn(),
  },
}));

const READY_GATE: CaptureQualityStatus = {
  isReady: true,
  framingPassed: true,
  distancePassed: true,
  lightingPassed: true,
  requiredJointsVisible: true,
  missingRequiredJoints: [],
  multiplePeopleDetected: false,
  patientSelected: true,
  selectedPersonId: 'track-lunge-1',
  trackingLost: false,
  prolongedGapDetected: false,
  guidanceMessageEn: 'Ready',
  guidanceMessageUr: 'تیار',
};

function buildForwardLungeAssignment(
  laterality: PrescribedLaterality,
  prescribedReps = 10,
  prescribedSets = 1,
  targetRange = 95,
): ExerciseWithAssignment {
  const def = SUPPORTED_EXERCISES.find(e => e.exercise_id === 9)!;
  return {
    ...def,
    isUnlocked: true,
    assignment: {
      assignment_id: `assign-lunge-${laterality.toLowerCase()}`,
      patient_id: 'p-lunge-1',
      exercise_id: 9,
      target_range: targetRange,
      prescribed_sets: prescribedSets,
      prescribed_reps: prescribedReps,
      status: 'unlocked',
      laterality,
    },
  };
}

/**
 * Builds a side-view Forward Lunge pose frame with an exact interior bent-knee angle
 * (hip–knee–ankle = leadKneeInteriorDeg, e.g. 175° standing -> 88° bottom) on `leadSide`.
 */
function buildForwardLungePoseFrame(params: {
  leadSide: 'left' | 'right';
  leadKneeInteriorDeg: number;
  timestampMs: number;
  frameIndex?: number;
  trailingKneeInteriorDeg?: number;
  occludeLeadAnkle?: boolean;
  occludeTrailingLeg?: boolean;
}): NormalizedPoseFrame {
  const {
    leadSide,
    leadKneeInteriorDeg,
    timestampMs,
    frameIndex = 1,
    trailingKneeInteriorDeg = 165,
    occludeLeadAnkle = false,
    occludeTrailingLeg = false,
  } = params;
  const trailingSide: 'left' | 'right' = leadSide === 'left' ? 'right' : 'left';

  // Flexion excursion = 180° - interior angle; shin stays vertical down (+y), thigh angles forward (+x)
  const excursionDeg = Math.max(0, Math.min(130, 180 - leadKneeInteriorDeg));
  const rad = (excursionDeg * Math.PI) / 180;
  const thighLen = 0.20;
  const shinLen = 0.20;

  const hipX = 0.44;
  const hipY = 0.48 + 0.14 * Math.sin(rad);
  const leadHip = { x: hipX, y: hipY };
  const leadKnee = {
    x: hipX + thighLen * Math.sin(rad),
    y: hipY + thighLen * Math.cos(rad),
  };
  const leadAnkle = {
    x: leadKnee.x,
    y: leadKnee.y + shinLen,
  };

  // Trailing leg: thigh points nearly straight down from hip, shin angles backward (-x)
  const backBendRad = ((180 - trailingKneeInteriorDeg) * Math.PI) / 180;
  const trailHip = { x: hipX - 0.02, y: hipY };
  const trailKnee = { x: trailHip.x, y: trailHip.y + thighLen };
  const trailAnkle = {
    x: trailKnee.x - shinLen * Math.sin(backBendRad),
    y: trailKnee.y + shinLen * Math.cos(backBendRad),
  };

  const coords: Record<Joint17Name, { x: number; y: number; missing?: boolean }> = {
    nose: { x: hipX, y: hipY - 0.34 },
    left_eye: { x: hipX - 0.01, y: hipY - 0.35 },
    right_eye: { x: hipX + 0.01, y: hipY - 0.35 },
    left_ear: { x: hipX - 0.02, y: hipY - 0.34 },
    right_ear: { x: hipX + 0.02, y: hipY - 0.34 },
    left_shoulder: { x: hipX, y: hipY - 0.26 },
    right_shoulder: {
      x: hipX - 0.01,
      y: hipY - 0.26,
      missing: occludeTrailingLeg && trailingSide === 'right',
    },
    left_elbow: { x: hipX, y: hipY - 0.14 },
    right_elbow: { x: hipX - 0.01, y: hipY - 0.14 },
    left_wrist: { x: hipX, y: hipY - 0.03 },
    right_wrist: { x: hipX - 0.01, y: hipY - 0.03 },
    left_hip: leadSide === 'left' ? leadHip : { ...trailHip, missing: occludeTrailingLeg },
    left_knee: leadSide === 'left' ? leadKnee : { ...trailKnee, missing: occludeTrailingLeg },
    left_ankle:
      leadSide === 'left'
        ? { ...leadAnkle, missing: occludeLeadAnkle }
        : { ...trailAnkle, missing: occludeTrailingLeg },
    right_hip: leadSide === 'right' ? leadHip : { ...trailHip, missing: occludeTrailingLeg },
    right_knee: leadSide === 'right' ? leadKnee : { ...trailKnee, missing: occludeTrailingLeg },
    right_ankle:
      leadSide === 'right'
        ? { ...leadAnkle, missing: occludeLeadAnkle }
        : { ...trailAnkle, missing: occludeTrailingLeg },
  };

  const joints = {} as NormalizedPoseFrame['joints'];
  const missingMask: boolean[] = [];
  for (let i = 0; i < COMMON_17_JOINTS.length; i++) {
    const name = COMMON_17_JOINTS[i];
    const pt = coords[name];
    const isMissing = Boolean(pt.missing);
    missingMask.push(isMissing);
    joints[name] = {
      index: i,
      name,
      x: pt.x,
      y: pt.y,
      z: 0,
      confidence: isMissing ? 0.05 : 0.96,
      isMissing,
      isInterpolated: false,
    };
  }

  return {
    timestampMs,
    frameIndex,
    source: 'MediaPipe',
    personId: 'track-lunge-1',
    joints,
    missingMask,
  };
}

describe('Forward Lunge (#9) — Anatomical Leg Lock, Bent-Knee Angles, Bilateral Split & Cycle FSM', () => {
  it('1. locks strictly onto LEFT or RIGHT leg landmarks without switching mid-repetition or on dropout', () => {
    const leftEx = buildForwardLungeAssignment('LEFT_ONLY', 10);
    const rightEx = buildForwardLungeAssignment('RIGHT_ONLY', 10);

    // Verify helper geometry produces the exact expected interior knee angle on the selected leg
    const bottomLeft = buildForwardLungePoseFrame({
      leadSide: 'left',
      leadKneeInteriorDeg: 86,
      trailingKneeInteriorDeg: 70, // Opposite (right) knee is bent even deeper (70° < 86°)
      timestampMs: 1000,
    });
    const measuredLeftKnee = calculateJointAngleDeg(
      bottomLeft.joints.left_hip,
      bottomLeft.joints.left_knee,
      bottomLeft.joints.left_ankle,
    );
    expect(Math.round(measuredLeftKnee)).toBe(86);

    // Analyzer keeps activeSide === 'left' and reads left knee (~86°), NOT right knee (70°)
    const leftAnalysis = analyzeForwardLungeFrame(bottomLeft, {
      protocol: forwardLungeProtocol,
      workingSide: 'left',
    });
    expect(leftAnalysis.isReliable).toBe(true);
    expect(leftAnalysis.activeSide).toBe('left');
    expect(Math.round(leftAnalysis.measurements.selected_knee_angle_deg!)).toBe(86);

    // If prescribed LEFT ankle drops out for 1 frame, overlay & analyzer do NOT switch to RIGHT leg
    const leftDropout = buildForwardLungePoseFrame({
      leadSide: 'left',
      leadKneeInteriorDeg: 88,
      trailingKneeInteriorDeg: 75,
      occludeLeadAnkle: true,
      timestampMs: 1160,
    });
    const dropoutAnalysis = analyzeForwardLungeFrame(leftDropout, {
      protocol: forwardLungeProtocol,
      workingSide: 'left',
    });
    expect(dropoutAnalysis.isReliable).toBe(false);

    const smoothedDropout = {} as NonNullable<
      Parameters<typeof computeRehab246AngleOverlayGeometry>[0]['smoothedJoints']
    >;
    const screenDropout: Partial<Record<Joint17Name, { x: number; y: number }>> = {};
    COMMON_17_JOINTS.forEach(name => {
      const j = leftDropout.joints[name];
      smoothedDropout[name] = {
        x: j.x,
        y: j.y,
        confidence: j.confidence,
        isMissing: j.isMissing,
        isInterpolated: false,
      };
      if (!j.isMissing) {
        screenDropout[name] = { x: j.x * 390, y: j.y * 844 };
      }
    });

    const overlayOnDropout = computeRehab246AngleOverlayGeometry({
      exerciseId: 9,
      frame: leftDropout,
      smoothedJoints: smoothedDropout,
      screenPoints: screenDropout,
      targetAngleDeg: 95,
      preferredSide: 'left',
      viewportWidth: 390,
      viewportHeight: 844,
    });
    expect(overlayOnDropout).toBeNull();

    // Full LEFT cycle with 1 mid-repetition left_ankle dropout frame pauses safely within grace,
    // stays locked to 'left', and records exact minKneeAngleDeg = 86°
    let leftState = createInitialRuleEngineState(1, 9);
    const kneeTrajectory = [175, 142, 112, 86, 88, 126, 174];
    let leftCompleted: ReturnType<typeof processFrameWithRuleEngine>['completedRepetition'] = null;
    kneeTrajectory.forEach((kneeDeg, idx) => {
      const f = buildForwardLungePoseFrame({
        leadSide: 'left',
        leadKneeInteriorDeg: kneeDeg,
        trailingKneeInteriorDeg: 72,
        occludeLeadAnkle: idx === 4, // 1-frame dropout right after bottom
        timestampMs: 2000 + idx * 160,
        frameIndex: idx + 1,
      });
      const out = processFrameWithRuleEngine(leftState, f, leftEx, 95, READY_GATE, 10, {
        workingSide: 'left',
      });
      leftState = out.state;
      expect(leftState.activeSide).toBe('left');
      if (out.completedRepetition) {
        leftCompleted = out.completedRepetition;
      }
    });
    expect(leftState.repCount).toBe(1);
    expect(leftCompleted).not.toBeNull();
    expect(leftCompleted!.isAccepted).toBe(true);
    expect(leftCompleted!.workingSide).toBe('left');
    expect(leftCompleted!.minKneeAngleDeg).toBe(86);
    expect(leftCompleted!.peakAngleDeg).toBe(94); // 180 - 86

    // Full RIGHT cycle locks strictly onto right_hip, right_knee, right_ankle and records minKneeAngleDeg = 89°
    let rightState = createInitialRuleEngineState(1, 9);
    let rightCompleted: ReturnType<typeof processFrameWithRuleEngine>['completedRepetition'] = null;
    [176, 140, 89, 128, 175].forEach((kneeDeg, idx) => {
      const f = buildForwardLungePoseFrame({
        leadSide: 'right',
        leadKneeInteriorDeg: kneeDeg,
        trailingKneeInteriorDeg: 74,
        occludeTrailingLeg: idx === 2, // Left trailing leg occluded at bottom -> right leg unaffected
        timestampMs: 5000 + idx * 180,
        frameIndex: idx + 10,
      });
      const out = processFrameWithRuleEngine(rightState, f, rightEx, 95, READY_GATE, 10, {
        workingSide: 'right',
      });
      rightState = out.state;
      expect(rightState.activeSide).toBe('right');
      if (out.completedRepetition) {
        rightCompleted = out.completedRepetition;
      }
    });
    expect(rightState.repCount).toBe(1);
    expect(rightCompleted).not.toBeNull();
    expect(rightCompleted!.workingSide).toBe('right');
    expect(rightCompleted!.minKneeAngleDeg).toBe(89);
    expect(rightCompleted!.peakAngleDeg).toBe(91);
  });

  it('2. rejects opposite-leg forward lunges when LEFT_ONLY is prescribed', () => {
    const leftEx = buildForwardLungeAssignment('LEFT_ONLY', 10);
    let state = createInitialRuleEngineState(1, 9);

    // Patient steps forward with RIGHT leg (175° -> 85° -> 175°) while prescribed LEFT leg trails
    [175, 140, 85, 125, 175].forEach((rightKneeDeg, idx) => {
      const wrongLegFrame = buildForwardLungePoseFrame({
        leadSide: 'right',
        leadKneeInteriorDeg: rightKneeDeg,
        trailingKneeInteriorDeg: rightKneeDeg < 110 ? 92 : 168,
        timestampMs: 1000 + idx * 180,
        frameIndex: idx + 1,
      });
      state = processFrameWithRuleEngine(state, wrongLegFrame, leftEx, 95, READY_GATE, 10, {
        workingSide: 'left',
      }).state;
    });

    expect(state.repCount).toBe(0);
    expect(state.activeSide).toBe('left');
  });

  it('3. redesigns lowering-and-rising FSM: counts consecutive valid cycles and prevents jitter, partial, hold, bounce, and spike errors', () => {
    const leftEx = buildForwardLungeAssignment('LEFT_ONLY', 10);
    let state = createInitialRuleEngineState(1, 9);
    let ts = 1000;

    const feedAngle = (kneeDeg: number, dtMs = 160) => {
      ts += dtMs;
      const f = buildForwardLungePoseFrame({
        leadSide: 'left',
        leadKneeInteriorDeg: kneeDeg,
        timestampMs: ts,
      });
      const out = processFrameWithRuleEngine(state, f, leftEx, 95, READY_GATE, 10, {
        workingSide: 'left',
      });
      state = out.state;
      return out.completedRepetition;
    };

    // A. Standing jitter (163°–178°) never triggers an attempt or count
    [176, 168, 163, 172, 165, 177].forEach(deg => feedAngle(deg));
    expect(state.repCount).toBe(0);
    expect(state.rejectedCount).toBe(0);

    // B. Single-frame teleport spike (177° -> 84° -> 176°) does NOT count a false rep
    feedAngle(84);
    feedAngle(176);
    expect(state.repCount).toBe(0);

    // C. Shallow half-lunge (176° -> 132° -> 175°; minKnee = 132°, excursion = 48° < target) -> rejected, 0 accepted
    [144, 132, 148, 175].forEach(deg => feedAngle(deg));
    expect(state.repCount).toBe(0);
    expect(state.rejectedCount).toBe(1);

    // D. Holding at bottom without rising (175° -> 140° -> 88° -> 87° -> 88° -> 89°) -> 0 accepted while down
    [140, 88, 87, 88, 89].forEach(deg => feedAngle(deg));
    expect(state.repCount).toBe(0);
    expect(state.forwardLungeTracker?.phase).toBe('BOTTOM');
    expect(Math.round(state.forwardLungeTracker?.minKneeAngleDeg ?? 180)).toBe(87);

    // E. Mid-ascent downward bounce (rises to 122°, dips deeper to 84°, then rises to 132° -> 174°)
    //    must complete as ONE single repetition (never 2) with minKneeAngleDeg = 84°!
    feedAngle(122); // RISING
    feedAngle(84);  // Dip deeper mid-rep -> stays in same cycle
    feedAngle(132); // RISING
    const bounceCompleted = feedAngle(174); // Full upright return -> 1 rep
    expect(state.repCount).toBe(1);
    expect(bounceCompleted).not.toBeNull();
    expect(bounceCompleted!.isAccepted).toBe(true);
    expect(bounceCompleted!.minKneeAngleDeg).toBe(84);

    // F. Duplicate frame timestamp does NOT double-count
    const dupOut = processFrameWithRuleEngine(
      state,
      buildForwardLungePoseFrame({ leadSide: 'left', leadKneeInteriorDeg: 174, timestampMs: ts }),
      leftEx,
      95,
      READY_GATE,
      10,
      { workingSide: 'left' },
    );
    expect(dupOut.completedRepetition).toBeNull();
    expect(dupOut.state.repCount).toBe(1);

    // G. Two more consecutive clean lowering-and-rising cycles count without missing any cycle (total = 3)
    ts += 450; // clear inter-rep cooldown
    [142, 91, 130, 173].forEach(deg => feedAngle(deg));
    expect(state.repCount).toBe(2);
    expect(state.forwardLungeTracker?.lastCompletedMinKneeAngleDeg).toBe(91);

    ts += 450;
    [138, 88, 126, 175].forEach(deg => feedAngle(deg));
    expect(state.repCount).toBe(3);
    expect(state.forwardLungeTracker?.lastCompletedMinKneeAngleDeg).toBe(88);
  });

  it('4. divides BOTH (BILATERAL) Forward Lunge repetitions equally between LEFT and RIGHT, completing LEFT before switching to RIGHT', async () => {
    // Unit verification of equal split helper & workflow initialization (10 prescribed -> 5 left + 5 right)
    expect(
      resolveTargetRepsPerSide({
        exerciseId: 9,
        prescribedReps: 10,
        mode: 'SEQUENTIAL_BILATERAL',
      }),
    ).toBe(5);
    expect(
      resolveTargetRepsPerSide({
        exerciseId: 9,
        prescribedReps: 10,
        mode: 'LEFT_ONLY',
      }),
    ).toBe(10);

    const wfInit = createInitialBilateralWorkflowState({
      exerciseId: 9,
      prescribedLaterality: 'BILATERAL',
      selectedOption: 'both',
      totalSets: 2,
      prescribedReps: 10,
    });
    expect(wfInit.mode).toBe('SEQUENTIAL_BILATERAL');
    expect(wfInit.targetRepsPerSide).toBe(5);
    expect(wfInit.activeSide).toBe('left');
    expect(wfInit.phase).toBe('ACTIVE_LEFT');

    // End-to-end hook integration: 10 prescribed bilateral Forward Lunges -> 5 LEFT reps -> switch -> 5 RIGHT reps
    const bilateralLungeEx = buildForwardLungeAssignment('BILATERAL', 10, 1, 95);
    let latestHook!: ReturnType<typeof usePoseTracking>;

    const Harness: React.FC = () => {
      latestHook = usePoseTracking({
        exercise: bilateralLungeEx,
        poseSource: 'MediaPipe',
        language: 'en',
        sessionId: 'sess-lunge-bilateral-10',
        initialLockedPersonId: 'track-lunge-1',
      });
      return null;
    };

    let renderer!: TestRenderer.ReactTestRenderer;
    await act(async () => {
      renderer = TestRenderer.create(<Harness />);
    });

    expect(latestHook.bilateralWorkflow.mode).toBe('SEQUENTIAL_BILATERAL');
    expect(latestHook.bilateralWorkflow.targetRepsPerSide).toBe(5);
    expect(latestHook.bilateralWorkflow.activeSide).toBe('left');

    let ts = 1000;
    let frameSeq = 1;
    const performOneCleanLunge = async (side: 'left' | 'right', bottomKneeDeg: number) => {
      // Smooth 17-sample lowering-and-rising profile (176° -> bottomKneeDeg -> 176°)
      // so OneEuroFilter joint smoothing tracks the physical knee bend accurately
      const depthSpan = 176 - bottomKneeDeg;
      const cycleAngles = Array.from({ length: 17 }, (_, i) =>
        Math.round(176 - depthSpan * Math.sin((Math.PI * i) / 16)),
      );
      for (const deg of cycleAngles) {
        ts += 80;
        frameSeq += 1;
        const f = buildForwardLungePoseFrame({
          leadSide: side,
          leadKneeInteriorDeg: deg,
          timestampMs: ts,
          frameIndex: frameSeq,
        });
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
                personId: 'track-lunge-1',
                frameIndex: frameSeq,
                boundingBox: { minX: 0.25, minY: 0.12, maxX: 0.75, maxY: 0.92 },
                centerX: 0.48,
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
      ts += 500;
    };

    // Complete all 5 LEFT repetitions first
    for (let r = 0; r < 5; r++) {
      await performOneCleanLunge('left', 88);
    }

    expect(latestHook.bilateralWorkflow.totalLeftReps).toBe(5);
    expect(latestHook.bilateralWorkflow.totalRightReps).toBe(0);
    expect(latestHook.bilateralWorkflow.phase).toBe('TRANSITION_TO_RIGHT');

    // Advance transition to RIGHT leg (completing left side before switching)
    ts += 3000;
    await act(async () => {
      latestHook.continueBilateralTransition(ts);
    });
    expect(latestHook.bilateralWorkflow.phase).toBe('ACTIVE_RIGHT');
    expect(latestHook.bilateralWorkflow.activeSide).toBe('right');

    // Complete all 5 RIGHT repetitions
    for (let r = 0; r < 5; r++) {
      await performOneCleanLunge('right', 90);
    }

    expect(latestHook.bilateralWorkflow.totalLeftReps).toBe(5);
    expect(latestHook.bilateralWorkflow.totalRightReps).toBe(5);
    expect(latestHook.bilateralWorkflow.completedSets).toBe(1);
    expect(latestHook.bilateralWorkflow.phase).toBe('SESSION_COMPLETE');

    const snapshot = latestHook.getLatestSessionSnapshot();
    const acceptedMetrics = snapshot.repetitionMetrics.filter(m => m.is_accepted !== false);
    expect(acceptedMetrics).toHaveLength(10);
    expect(
      acceptedMetrics
        .slice(0, 5)
        .every(
          m =>
            m.working_side === 'left' &&
            typeof m.min_knee_angle_deg === 'number' &&
            m.min_knee_angle_deg >= 84 &&
            m.min_knee_angle_deg <= 95,
        ),
    ).toBe(true);
    expect(
      acceptedMetrics
        .slice(5, 10)
        .every(
          m =>
            m.working_side === 'right' &&
            typeof m.min_knee_angle_deg === 'number' &&
            m.min_knee_angle_deg >= 86 &&
            m.min_knee_angle_deg <= 97,
        ),
    ).toBe(true);

    // Session summary aggregates 5 left + 5 right = 10 total reps, 1/1 completed sets, 100% completion
    const summary = sessionService.buildLocalSessionSummary({
      sessionId: 'sess-lunge-bilateral-10',
      exercise: bilateralLungeEx,
      startedAt: new Date(1000).toISOString(),
      completedAt: new Date(ts).toISOString(),
      setsCompleted: snapshot.bilateralWorkflow.completedSets,
      postSessionPain: 1,
      repetitionMetrics: snapshot.repetitionMetrics,
      detectedViolations: snapshot.allViolations,
      workingSide: 'bilateral',
    });
    expect(summary.rep_count).toBe(10);
    expect(summary.sets_completed).toBe(1);
    expect(summary.bilateral_summary?.left_reps).toBe(5);
    expect(summary.bilateral_summary?.right_reps).toBe(5);
    expect(summary.bilateral_summary?.prescribed_reps_per_side).toBe(5);
    expect(summary.bilateral_summary?.overall_bilateral_completion_pct).toBe(100);

    // Also verify multi-set transition helper resets back to LEFT cleanly on next set
    let multiSetWf = createInitialBilateralWorkflowState({
      exerciseId: 9,
      prescribedLaterality: 'BILATERAL',
      selectedOption: 'both',
      totalSets: 2,
      prescribedReps: 4, // 2 left + 2 right per set
    });
    expect(multiSetWf.targetRepsPerSide).toBe(2);
    expect(advanceBilateralTransition({ ...multiSetWf, phase: 'TRANSITION_TO_RIGHT' }, 5000).activeSide).toBe('right');

    await act(async () => {
      renderer.unmount();
    });
  });
});
