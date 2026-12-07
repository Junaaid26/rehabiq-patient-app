import {
  ExerciseSessionRecord,
  SessionReport,
  SharePreference,
  SharingMode,
} from '../../types';
import { apiClient } from '../api/apiClient';

export type ShareProgressStage =
  | 'uploading_video'
  | 'saving_preference'
  | 'completed';

export interface ShareSubmissionInput {
  session: ExerciseSessionRecord;
  mode: SharingMode;
  consentGiven: boolean;
  localVideoUri?: string | null;
  poseEvidenceUri?: string | null;
  onProgress?: (stage: ShareProgressStage) => void;
  onUploadProgress?: (percent: number) => void;
}

export interface ShareSubmissionResult {
  sharePreference: SharePreference;
  report: SessionReport;
  originalVideoUploaded: boolean;
}

/**
 * Prepares and validates the patient's sharing payload according to Section 4.E & Section 10.1:
 * - Option 1 ('video'): Requires explicit consent; includes original session video URI.
 * - Option 2 ('report-only'): Shares form scores, repetitions, detected errors, timestamps,
 *   and pose/skeleton evidence ONLY. Guarantees original video is NEVER uploaded (`video_uri: null`).
 */
export function buildConsentControlledSharePayload(
  input: ShareSubmissionInput,
): {
  mode: SharingMode;
  consent_given: boolean;
  video_uri: string | null;
  pose_evidence_uri: string | null;
  summary_metrics: SessionReport['summary_metrics'];
} {
  if (!input.consentGiven) {
    throw new Error(
      'Explicit patient consent is required before sharing session data or video.',
    );
  }

  if (input.mode === 'video' && !input.localVideoUri) {
    throw new Error(
      'Original video URI is required when selecting Option 1 (Share Original Video).',
    );
  }

  // Strict privacy guarantee: report-only mode NEVER includes or uploads the original video URI
  const sanitizedVideoUri =
    input.mode === 'video' ? (input.localVideoUri ?? null) : null;

  const correctReps = input.session.repetition_metrics.filter(
    m => m.temporal_classification === 'correct',
  ).length;
  const incorrectReps = input.session.repetition_metrics.filter(
    m => m.temporal_classification === 'incorrect',
  ).length;
  const hasTemporalPredictions = correctReps + incorrectReps > 0;

  const avgRom =
    input.session.repetition_metrics.length > 0
      ? Math.round(
          input.session.repetition_metrics.reduce(
            (sum, m) => sum + m.peak_angle_deg,
            0,
          ) / input.session.repetition_metrics.length,
        )
      : 0;

  const targetRom =
    input.session.repetition_metrics[0]?.target_angle_deg ?? 90;

  return {
    mode: input.mode,
    consent_given: input.consentGiven,
    video_uri: sanitizedVideoUri,
    pose_evidence_uri:
      input.poseEvidenceUri ??
      `pose-skeleton-evidence://${input.session.session_id}/17joint-sequence.json`,
    summary_metrics: {
      total_reps: input.session.rep_count,
      completed_sets: input.session.sets_completed,
      mean_form_score: input.session.mean_form_score,
      correct_reps: hasTemporalPredictions ? correctReps : null,
      incorrect_reps: hasTemporalPredictions ? incorrectReps : null,
      average_rom_deg: avgRom,
      target_rom_deg: targetRom,
      post_session_pain: input.session.post_session_pain,
      detected_errors_count: input.session.detected_violations.length,
    },
  };
}

const CHUNK_UPLOAD_THRESHOLD_BYTES = 5 * 1024 * 1024; // 5 MB
const DEFAULT_CHUNK_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB per chunk

export class SharingService {
  /**
   * Uploads a local recorded video file to the backend session storage endpoint
   * and returns the server-verified storage URI. Uses resumable 5 MB chunked
   * uploads with per-chunk retry for recordings > 5 MB (resolving the 50 MB limit
   * while preserving video quality).
   */
  public async uploadSessionVideo(
    sessionId: string,
    localVideoUri: string,
    onUploadProgress?: (percent: number) => void,
  ): Promise<string> {
    const token = apiClient.getAccessToken();
    const baseUrl = apiClient.getBaseUrl();
    const authHeaders: Record<string, string> = token
      ? { Authorization: `Bearer ${token}` }
      : {};

    const fileResp = await fetch(localVideoUri);
    if (!fileResp.ok) {
      throw new Error(
        'Recorded exercise video file could not be read on this device. Please try sharing Report Only or record a new session.',
      );
    }
    const videoBlob = await fileResp.blob();
    if (!videoBlob || videoBlob.size === 0) {
      throw new Error(
        'Recorded video file is empty. Switch to Report Only to share your clinical metrics.',
      );
    }

    onUploadProgress?.(5);

    // Use chunked upload for files > 5 MB (supports large recordings well past 50 MB reliably)
    if (videoBlob.size > CHUNK_UPLOAD_THRESHOLD_BYTES && typeof videoBlob.slice === 'function') {
      const initResp = await fetch(
        `${baseUrl}/sessions/${sessionId}/video/chunks/init`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...authHeaders,
          },
        },
      );
      if (!initResp.ok) {
        throw new Error(`Could not initialize chunked video upload (HTTP ${initResp.status}).`);
      }
      const initData = (await initResp.json()) as {
        upload_id: string;
        chunk_size_bytes?: number;
      };
      const chunkSize = initData.chunk_size_bytes || DEFAULT_CHUNK_SIZE_BYTES;
      const totalChunks = Math.ceil(videoBlob.size / chunkSize);

      for (let idx = 0; idx < totalChunks; idx++) {
        const start = idx * chunkSize;
        const end = Math.min(videoBlob.size, start + chunkSize);
        const chunkBlob = videoBlob.slice(start, end, 'application/octet-stream');

        let lastErr: Error | null = null;
        for (let attempt = 1; attempt <= 3; attempt++) {
          try {
            const chunkResp = await fetch(
              `${baseUrl}/sessions/${sessionId}/video/chunks/${initData.upload_id}/${idx}`,
              {
                method: 'PUT',
                headers: {
                  'Content-Type': 'application/octet-stream',
                  ...authHeaders,
                },
                body: chunkBlob,
              },
            );
            if (!chunkResp.ok) {
              throw new Error(`Chunk ${idx + 1}/${totalChunks} failed (HTTP ${chunkResp.status}).`);
            }
            lastErr = null;
            break;
          } catch (err) {
            lastErr = err instanceof Error ? err : new Error(String(err));
            if (attempt < 3) {
              await new Promise(resolve => setTimeout(resolve, 400 * attempt));
            }
          }
        }
        if (lastErr) {
          throw lastErr;
        }
        onUploadProgress?.(Math.min(95, Math.round(((idx + 1) / totalChunks) * 90) + 5));
      }

      const completeResp = await fetch(
        `${baseUrl}/sessions/${sessionId}/video/chunks/${initData.upload_id}/complete`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...authHeaders,
          },
          body: JSON.stringify({ total_chunks: totalChunks }),
        },
      );
      if (!completeResp.ok) {
        let detail = `Failed to finalize video upload (HTTP ${completeResp.status}).`;
        try {
          const errJson = (await completeResp.json()) as { detail?: string };
          if (errJson.detail) detail = errJson.detail;
        } catch {
          // ignore
        }
        throw new Error(detail);
      }
      const completeData = (await completeResp.json()) as { video_uri: string };
      if (!completeData.video_uri) {
        throw new Error('Backend did not return a stored video URI after chunk assembly.');
      }
      onUploadProgress?.(100);
      return completeData.video_uri;
    }

    // Direct streaming upload for smaller videos (<= 5 MB) with 1 retry
    let uploadResp: Response | null = null;
    for (let attempt = 1; attempt <= 2; attempt++) {
      uploadResp = await fetch(`${baseUrl}/sessions/${sessionId}/video`, {
        method: 'POST',
        headers: {
          'Content-Type': 'video/mp4',
          ...authHeaders,
        },
        body: videoBlob,
      });
      if (uploadResp.ok || attempt === 2) {
        break;
      }
      await new Promise(resolve => setTimeout(resolve, 400));
    }

    if (!uploadResp || !uploadResp.ok) {
      let detail = `Video upload failed (HTTP ${uploadResp?.status ?? 0}).`;
      try {
        const errJson = (await uploadResp?.json()) as { detail?: string };
        if (errJson?.detail) detail = errJson.detail;
      } catch {
        // ignore JSON parse errors
      }
      throw new Error(detail);
    }

    const data = (await uploadResp.json()) as { video_uri: string };
    if (!data.video_uri) {
      throw new Error('Backend did not return a stored video URI after upload.');
    }
    onUploadProgress?.(100);
    return data.video_uri;
  }

  public async submitSessionSharingChoice(
    input: ShareSubmissionInput,
  ): Promise<ShareSubmissionResult> {
    let resolvedVideoUri = input.localVideoUri ?? null;

    // When Option 1 (Share Original Video) is chosen with a local file:// recording,
    // upload the actual video bytes first so the backend has a playable physical file.
    if (
      input.mode === 'video' &&
      input.consentGiven &&
      resolvedVideoUri &&
      resolvedVideoUri.startsWith('file://')
    ) {
      input.onProgress?.('uploading_video');
      resolvedVideoUri = await this.uploadSessionVideo(
        input.session.session_id,
        resolvedVideoUri,
        input.onUploadProgress,
      );
    }

    input.onProgress?.('saving_preference');
    const payload = buildConsentControlledSharePayload({
      ...input,
      localVideoUri: resolvedVideoUri,
    });

    const response = await apiClient.request<{
      share_preference: SharePreference;
      report: SessionReport;
    }>(`/sessions/${input.session.session_id}/share`, {
      method: 'POST',
      body: JSON.stringify(payload),
    });

    input.onProgress?.('completed');
    return {
      sharePreference: response.share_preference,
      report: response.report,
      originalVideoUploaded:
        response.share_preference.mode === 'video' &&
        response.share_preference.video_uri !== null,
    };
  }

  public async revokeSessionSharing(sessionId: string): Promise<void> {
    await apiClient.request<{ session_id: string; consent_given: boolean; status: string }>(
      `/sessions/${sessionId}/share`,
      {
        method: 'DELETE',
      },
    );
  }
}

export const sharingService = new SharingService();
