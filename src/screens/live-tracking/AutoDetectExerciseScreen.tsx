import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraFormat,
  useFrameProcessor,
} from 'react-native-vision-camera';
import { useRunOnJS } from 'react-native-worklets-core';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { LiveSkeletonOverlay } from '../../components/camera/LiveSkeletonOverlay';
import { useAppContext } from '../../context/AppContext';
import {
  convertNativeDetectionsToCandidates,
  getNativePosePlugin,
  RawDetectedPerson,
} from '../../services/pose/nativePosePlugin';
import {
  interpolateShortPoseGaps,
  normalizeToCommon17Joints,
} from '../../services/pose/poseNormalizer';
import { PersonTracker } from '../../services/pose/personTracker';
import {
  STAGE1_EXERCISE_MAPPINGS,
  STAGE1_MODEL_CONFIG,
  Stage1ExerciseKey,
} from '../../services/ai/stage1ExerciseModelConfig';
import {
  stage1ExerciseInferenceService,
  Stage1PredictionResult,
  Stage1StabilitySnapshot,
  Stage1StabilityTracker,
} from '../../services/ai/stage1ExerciseInferenceService';
import { azureSpeechService } from '../../services/speech/azureSpeechService';
import {
  ExerciseWithAssignment,
  NormalizedPoseFrame,
} from '../../types';

export interface AutoDetectExerciseScreenProps {
  onBack: () => void;
  onStartDetectedUnlockedExercise: (
    exercise: ExerciseWithAssignment,
    lockedPersonId: string | null,
  ) => void;
  onNavigateToLibrary: () => void;
}

export const AutoDetectExerciseScreen: React.FC<
  AutoDetectExerciseScreenProps
> = ({ onBack, onStartDetectedUnlockedExercise, onNavigateToLibrary }) => {
  const insets = useSafeAreaInsets();
  const { exercises, poseSource, strings, language, isRTL } = useAppContext();
  const isUr = language === 'ur';

  const [cameraPosition, setCameraPosition] = useState<'front' | 'back'>('front');
  const device = useCameraDevice(cameraPosition);
  const format = useCameraFormat(device, [
    { videoResolution: { width: 1280, height: 720 } },
    { fps: 30 },
  ]);
  const posePlugin = useMemo(() => getNativePosePlugin(), []);

  const [viewportDims, setViewportDims] = useState<{ width: number; height: number }>({
    width: 390,
    height: 844,
  });
  const [currentFrame, setCurrentFrame] = useState<NormalizedPoseFrame | null>(null);
  const [bufferedFrames, setBufferedFrames] = useState<number>(0);
  const [latestPrediction, setLatestPrediction] =
    useState<Stage1PredictionResult | null>(null);
  const [snapshot, setSnapshot] = useState<Stage1StabilitySnapshot>({
    verdict: 'buffering',
    rawPrediction: null,
    confirmedExerciseKey: null,
    confirmedAppExerciseId: null,
    confirmedDisplayNameEn: null,
    confirmedDisplayNameUr: null,
    confirmedConfidence: null,
    consecutiveMatches: 0,
    requiredConsecutive: STAGE1_MODEL_CONFIG.MIN_CONSECUTIVE_WINDOWS,
  });

  const unlockedIdSet = useMemo(
    () => new Set(exercises.filter(e => e.isUnlocked).map(e => e.exercise_id)),
    [exercises],
  );

  const trackerRef = useRef<PersonTracker>(new PersonTracker(45));
  const shortBufferRef = useRef<NormalizedPoseFrame[]>([]);
  const stage1BufferRef = useRef<NormalizedPoseFrame[]>([]);
  const stabilityRef = useRef<Stage1StabilityTracker>(
    new Stage1StabilityTracker(STAGE1_MODEL_CONFIG.MIN_CONSECUTIVE_WINDOWS),
  );
  const frameCounterRef = useRef<number>(0);
  const lastInferenceMsRef = useRef<number>(0);
  const lastLockedTrackIdRef = useRef<string | null>(null);
  const lastSpokenVerdictKeyRef = useRef<string | null>(null);
  const isFrozenRef = useRef<boolean>(false);

  useEffect(() => {
    stage1ExerciseInferenceService.initialize();
    return () => {
      azureSpeechService.stopSpeech();
    };
  }, []);

  const handleResetScan = useCallback(() => {
    stage1BufferRef.current = [];
    shortBufferRef.current = [];
    stabilityRef.current.reset();
    lastInferenceMsRef.current = 0;
    lastSpokenVerdictKeyRef.current = null;
    isFrozenRef.current = false;
    setBufferedFrames(0);
    setLatestPrediction(null);
    setSnapshot({
      verdict: 'buffering',
      rawPrediction: null,
      confirmedExerciseKey: null,
      confirmedAppExerciseId: null,
      confirmedDisplayNameEn: null,
      confirmedDisplayNameUr: null,
      confirmedConfidence: null,
      consecutiveMatches: 0,
      requiredConsecutive: STAGE1_MODEL_CONFIG.MIN_CONSECUTIVE_WINDOWS,
    });
  }, []);

  const onRawDetections = useRunOnJS(
    (rawDetections: RawDetectedPerson[]) => {
      if (isFrozenRef.current) {
        return;
      }
      const now = Date.now();
      frameCounterRef.current += 1;

      const candidates = convertNativeDetectionsToCandidates(
        rawDetections || [],
        cameraPosition === 'front',
        poseSource,
      );
      const trackRes = trackerRef.current.update(candidates, now);
      const locked = trackRes.lockedPerson;

      if (!locked || trackRes.focusStatus === 'lost') {
        setCurrentFrame(null);
        shortBufferRef.current = [];
        if (stage1BufferRef.current.length > 0) {
          stage1BufferRef.current = [];
          stabilityRef.current.reset();
          setBufferedFrames(0);
        }
        return;
      }

      lastLockedTrackIdRef.current = locked.trackId;

      const rawNorm = normalizeToCommon17Joints(
        locked.rawLandmarks,
        poseSource,
        frameCounterRef.current,
        now,
        locked.trackId,
        0.1,
        undefined,
        locked.namedJoints,
      );
      const nextShort = [...shortBufferRef.current.slice(-29), rawNorm];
      const interp = interpolateShortPoseGaps(nextShort);
      shortBufferRef.current = interp;
      const latestFrame = interp[interp.length - 1];
      setCurrentFrame(latestFrame);

      const torsoPresent =
        !latestFrame.joints.left_shoulder?.isMissing &&
        !latestFrame.joints.right_shoulder?.isMissing &&
        !latestFrame.joints.left_hip?.isMissing &&
        !latestFrame.joints.right_hip?.isMissing;

      if (!torsoPresent) {
        return;
      }

      if (stage1BufferRef.current.length >= STAGE1_MODEL_CONFIG.MAX_BUFFER_FRAMES) {
        stage1BufferRef.current.shift();
      }
      stage1BufferRef.current.push(latestFrame);
      const bufLen = stage1BufferRef.current.length;

      if (
        bufLen >= STAGE1_MODEL_CONFIG.MIN_LIVE_FRAMES &&
        (lastInferenceMsRef.current === 0 || now - lastInferenceMsRef.current >= 1200)
      ) {
        lastInferenceMsRef.current = now;
        const pred = stage1ExerciseInferenceService.predictFromPoseFrames(
          stage1BufferRef.current,
          { confidenceThreshold: STAGE1_MODEL_CONFIG.CONFIDENCE_THRESHOLD },
        );
        const snap = stabilityRef.current.evaluateForAutoDetect(
          pred,
          unlockedIdSet,
        );
        setBufferedFrames(bufLen);
        setLatestPrediction(pred);
        setSnapshot(snap);

        if (
          snap.verdict === 'detected_unlocked' ||
          snap.verdict === 'detected_locked'
        ) {
          isFrozenRef.current = true;
          const spokenKey = `${snap.verdict}:${snap.confirmedExerciseKey}`;
          if (lastSpokenVerdictKeyRef.current !== spokenKey) {
            lastSpokenVerdictKeyRef.current = spokenKey;
            const enName = snap.confirmedDisplayNameEn ?? 'exercise';
            const urName = snap.confirmedDisplayNameUr ?? 'ورزش';
            if (snap.verdict === 'detected_unlocked') {
              void azureSpeechService.speakCue(
                `${enName} detected and unlocked in your care plan. Ready to start Stage 2 tracking.`,
                `${urName} کی شناخت ہو گئی ہے اور یہ آپ کے کیئر پلان میں کھلی ہوئی ہے۔`,
                language,
                now,
                true,
              );
            } else {
              void azureSpeechService.speakCue(
                `${enName} detected, but this exercise is locked. Please ask your physiotherapist to assign it.`,
                `${urName} کی شناخت ہوئی ہے لیکن یہ ورزش آپ کے فزیو تھراپسٹ نے تفویض نہیں کی۔`,
                language,
                now,
                true,
              );
            }
          }
        }
      } else if (bufLen === 1 || bufLen % 5 === 0 || bufLen === STAGE1_MODEL_CONFIG.MIN_LIVE_FRAMES) {
        setBufferedFrames(bufLen);
      }
    },
    [cameraPosition, poseSource, unlockedIdSet, language],
  );

  const frameProcessor = useFrameProcessor(
    frame => {
      'worklet';
      if (!posePlugin) {
        return;
      }
      const raw = posePlugin.call(frame) as RawDetectedPerson[] | undefined;
      onRawDetections(raw ?? []);
    },
    [posePlugin, onRawDetections],
  );

  const matchedExercise = useMemo(() => {
    if (snapshot.confirmedAppExerciseId === null) {
      return null;
    }
    return (
      exercises.find(e => e.exercise_id === snapshot.confirmedAppExerciseId) ??
      null
    );
  }, [exercises, snapshot.confirmedAppExerciseId]);

  const topCandidates = useMemo(() => {
    if (!latestPrediction?.allProbabilities) {
      return [];
    }
    return STAGE1_EXERCISE_MAPPINGS.map(m => ({
      mapping: m,
      prob: latestPrediction.allProbabilities?.[m.exerciseKey as Stage1ExerciseKey] ?? 0,
      isUnlocked: unlockedIdSet.has(m.appExerciseId),
    }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 3);
  }, [latestPrediction, unlockedIdSet]);

  const topPad = Math.max(insets.top, 14) + 6;
  const bottomPad = Math.max(insets.bottom, 16) + 10;

  return (
    <View
      style={styles.root}
      onLayout={e => {
        const { width, height } = e.nativeEvent.layout;
        if (width > 0 && height > 0) {
          setViewportDims({ width, height });
        }
      }}>
      {device ? (
        <Camera
          style={StyleSheet.absoluteFill}
          device={device}
          format={format}
          isActive={true}
          frameProcessor={frameProcessor}
          pixelFormat="yuv"
        />
      ) : (
        <View style={styles.noCameraBg}>
          <Text style={styles.noCameraText}>
            {isUr ? 'کیمرہ دستیاب نہیں ہے' : 'Camera device unavailable'}
          </Text>
        </View>
      )}

      {currentFrame ? (
        <View style={StyleSheet.absoluteFill} pointerEvents="none">
          <LiveSkeletonOverlay
            frame={currentFrame}
            containerWidth={viewportDims.width}
            containerHeight={viewportDims.height}
            activeViolations={[]}
          />
        </View>
      ) : null}

      {/* Top Header Bar */}
      <View
        style={[
          styles.topBar,
          { paddingTop: topPad },
          isRTL ? styles.rowReverse : styles.rowNormal,
        ]}>
        <TouchableOpacity
          testID="auto-detect-back-btn"
          style={styles.headerBtn}
          onPress={onBack}>
          <Text style={styles.headerBtnText}>
            {isRTL ? '→' : '←'} {strings.autoDetect.backButton}
          </Text>
        </TouchableOpacity>

        <View style={styles.titleBlock}>
          <Text style={styles.titleText}>{strings.autoDetect.screenTitle}</Text>
          <Text style={styles.subtitleText}>{strings.autoDetect.supportedNote}</Text>
        </View>

        <TouchableOpacity
          testID="auto-detect-flip-btn"
          style={styles.headerBtn}
          onPress={() =>
            setCameraPosition(prev => (prev === 'front' ? 'back' : 'front'))
          }>
          <Text style={styles.headerBtnText}>
            ⟳ {strings.autoDetect.switchCameraButton}
          </Text>
        </TouchableOpacity>
      </View>

      <View style={styles.spacer} />

      {/* Bottom Stage 1 Recognition & Care-Plan Routing Panel */}
      <View style={[styles.bottomSheet, { paddingBottom: bottomPad }]}>
        {snapshot.verdict === 'detected_unlocked' && matchedExercise ? (
          <View testID="auto-detect-unlocked-card" style={styles.unlockedCard}>
            <View style={styles.badgeUnlocked}>
              <Text style={styles.badgeUnlockedText}>
                ✓ {strings.autoDetect.unlockedBadge}
              </Text>
            </View>
            <Text style={[styles.detectedName, isUr && styles.textRight]}>
              {isUr
                ? matchedExercise.name_ur
                : (matchedExercise.clinical_alias ?? matchedExercise.name)}
            </Text>
            <Text style={[styles.confidenceMeta, isUr && styles.textRight]}>
              {`${strings.autoDetect.confidenceLabel}: ${Math.round((snapshot.confirmedConfidence ?? 0) * 100)}% • Stage 1 GRU`}
            </Text>
            <Text style={[styles.hintText, isUr && styles.textRight]}>
              {strings.autoDetect.unlockedHint}
            </Text>
            <TouchableOpacity
              testID="auto-detect-start-stage2-btn"
              style={styles.primaryActionBtn}
              onPress={() =>
                onStartDetectedUnlockedExercise(
                  matchedExercise,
                  lastLockedTrackIdRef.current,
                )
              }>
              <Text style={styles.primaryActionText}>
                {strings.autoDetect.startDetectedButton} {isRTL ? '←' : '→'}
              </Text>
            </TouchableOpacity>
            <TouchableOpacity
              testID="auto-detect-rescan-btn"
              style={styles.secondaryActionBtn}
              onPress={handleResetScan}>
              <Text style={styles.secondaryActionText}>
                {strings.autoDetect.scanAgainButton}
              </Text>
            </TouchableOpacity>
          </View>
        ) : snapshot.verdict === 'detected_locked' ? (
          <View testID="auto-detect-locked-card" style={styles.lockedCard}>
            <View style={styles.badgeLocked}>
              <Text style={styles.badgeLockedText}>
                🔒 {strings.autoDetect.lockedBadge}
              </Text>
            </View>
            <Text style={[styles.detectedName, isUr && styles.textRight]}>
              {isUr
                ? (snapshot.confirmedDisplayNameUr ?? snapshot.confirmedExerciseKey)
                : (snapshot.confirmedDisplayNameEn ?? snapshot.confirmedExerciseKey)}
            </Text>
            <Text style={[styles.confidenceMeta, isUr && styles.textRight]}>
              {`${strings.autoDetect.confidenceLabel}: ${Math.round((snapshot.confirmedConfidence ?? 0) * 100)}% • Stage 2 Blocked`}
            </Text>
            <Text style={[styles.hintText, isUr && styles.textRight]}>
              {strings.autoDetect.lockedHint}
            </Text>
            <TouchableOpacity
              testID="auto-detect-rescan-locked-btn"
              style={styles.primaryActionBtn}
              onPress={handleResetScan}>
              <Text style={styles.primaryActionText}>
                {strings.autoDetect.scanAgainButton}
              </Text>
            </TouchableOpacity>
            <TouchableOpacity
              testID="auto-detect-library-btn"
              style={styles.secondaryActionBtn}
              onPress={onNavigateToLibrary}>
              <Text style={styles.secondaryActionText}>
                {strings.autoDetect.backToPlanButton}
              </Text>
            </TouchableOpacity>
          </View>
        ) : (
          <View testID="auto-detect-scanning-card" style={styles.scanningCard}>
            <Text style={[styles.scanningTitle, isUr && styles.textRight]}>
              {bufferedFrames < STAGE1_MODEL_CONFIG.MIN_LIVE_FRAMES
                ? `${strings.autoDetect.bufferingHint}: ${bufferedFrames}/${STAGE1_MODEL_CONFIG.MIN_LIVE_FRAMES}`
                : strings.autoDetect.scanningHint}
            </Text>
            <Text style={[styles.scanningSub, isUr && styles.textRight]}>
              {strings.autoDetect.subtitle}
            </Text>

            {topCandidates.length > 0 ? (
              <View style={styles.candidatesWrap}>
                {topCandidates.map(({ mapping, prob, isUnlocked }) => (
                  <View key={mapping.exerciseKey} style={styles.candidateRow}>
                    <View style={styles.candidateLabelRow}>
                      <Text style={styles.candidateName} numberOfLines={1}>
                        {isUnlocked ? '✓ ' : '🔒 '}
                        {isUr ? mapping.displayNameUr : mapping.displayNameEn}
                      </Text>
                      <Text style={styles.candidatePct}>
                        {Math.round(prob * 100)}%
                      </Text>
                    </View>
                    <View style={styles.barTrack}>
                      <View
                        style={[
                          styles.barFill,
                          isUnlocked ? styles.barFillUnlocked : styles.barFillLocked,
                          { width: `${Math.min(100, Math.round(prob * 100))}%` },
                        ]}
                      />
                    </View>
                  </View>
                ))}
              </View>
            ) : null}
          </View>
        )}
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: '#0F172A',
  },
  noCameraBg: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: '#1E293B',
    alignItems: 'center',
    justifyContent: 'center',
  },
  noCameraText: {
    color: '#CBD5E1',
    fontSize: 15,
    fontWeight: '600',
  },
  rowNormal: { flexDirection: 'row' },
  rowReverse: { flexDirection: 'row-reverse' },
  textRight: { textAlign: 'right' },
  topBar: {
    paddingHorizontal: 14,
    paddingBottom: 10,
    backgroundColor: 'rgba(15, 23, 42, 0.78)',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  headerBtn: {
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 10,
    backgroundColor: 'rgba(30, 41, 59, 0.9)',
    borderWidth: 1,
    borderColor: 'rgba(148, 163, 184, 0.35)',
  },
  headerBtnText: {
    color: '#F8FAFC',
    fontSize: 12,
    fontWeight: '700',
  },
  titleBlock: {
    flex: 1,
    alignItems: 'center',
  },
  titleText: {
    color: '#FFFFFF',
    fontSize: 15,
    fontWeight: '800',
  },
  subtitleText: {
    color: '#94A3B8',
    fontSize: 10,
    fontWeight: '600',
    marginTop: 2,
    textAlign: 'center',
  },
  spacer: { flex: 1 },
  bottomSheet: {
    paddingHorizontal: 16,
    paddingTop: 12,
  },
  scanningCard: {
    backgroundColor: 'rgba(15, 23, 42, 0.9)',
    borderRadius: 18,
    padding: 16,
    borderWidth: 1,
    borderColor: 'rgba(56, 189, 248, 0.4)',
  },
  scanningTitle: {
    color: '#38BDF8',
    fontSize: 15,
    fontWeight: '800',
  },
  scanningSub: {
    color: '#CBD5E1',
    fontSize: 12,
    fontWeight: '500',
    marginTop: 4,
  },
  candidatesWrap: {
    marginTop: 12,
    gap: 8,
  },
  candidateRow: {
    gap: 4,
  },
  candidateLabelRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  candidateName: {
    color: '#F1F5F9',
    fontSize: 12,
    fontWeight: '700',
    flex: 1,
  },
  candidatePct: {
    color: '#94A3B8',
    fontSize: 12,
    fontWeight: '800',
    fontVariant: ['tabular-nums'],
  },
  barTrack: {
    height: 6,
    borderRadius: 3,
    backgroundColor: 'rgba(148, 163, 184, 0.22)',
    overflow: 'hidden',
  },
  barFill: {
    height: '100%',
    borderRadius: 3,
  },
  barFillUnlocked: {
    backgroundColor: '#10B981',
  },
  barFillLocked: {
    backgroundColor: '#F59E0B',
  },
  unlockedCard: {
    backgroundColor: 'rgba(6, 78, 59, 0.94)',
    borderRadius: 18,
    padding: 16,
    borderWidth: 1.5,
    borderColor: '#34D399',
  },
  lockedCard: {
    backgroundColor: 'rgba(120, 53, 15, 0.94)',
    borderRadius: 18,
    padding: 16,
    borderWidth: 1.5,
    borderColor: '#FBBF24',
  },
  badgeUnlocked: {
    alignSelf: 'flex-start',
    backgroundColor: 'rgba(16, 185, 129, 0.25)',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
    marginBottom: 8,
  },
  badgeUnlockedText: {
    color: '#A7F3D0',
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.5,
  },
  badgeLocked: {
    alignSelf: 'flex-start',
    backgroundColor: 'rgba(245, 158, 11, 0.25)',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
    marginBottom: 8,
  },
  badgeLockedText: {
    color: '#FDE68A',
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.5,
  },
  detectedName: {
    color: '#FFFFFF',
    fontSize: 20,
    fontWeight: '800',
  },
  confidenceMeta: {
    color: 'rgba(255, 255, 255, 0.85)',
    fontSize: 12,
    fontWeight: '700',
    marginTop: 2,
  },
  hintText: {
    color: 'rgba(255, 255, 255, 0.9)',
    fontSize: 13,
    lineHeight: 18,
    marginTop: 8,
    marginBottom: 14,
  },
  primaryActionBtn: {
    backgroundColor: '#FFFFFF',
    borderRadius: 12,
    paddingVertical: 12,
    alignItems: 'center',
    marginBottom: 8,
  },
  primaryActionText: {
    color: '#064E3B',
    fontSize: 14,
    fontWeight: '800',
  },
  secondaryActionBtn: {
    backgroundColor: 'rgba(255, 255, 255, 0.14)',
    borderRadius: 12,
    paddingVertical: 10,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: 'rgba(255, 255, 255, 0.25)',
  },
  secondaryActionText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '700',
  },
});
