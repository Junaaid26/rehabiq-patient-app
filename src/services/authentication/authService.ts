import { PatientProfile, SupportedLanguage } from '../../types';
import { ApiError, apiClient } from '../api/apiClient';

const AUTH_TOKEN_KEY = '@rehabiq/auth_token';
const PATIENT_PROFILE_KEY = '@rehabiq/patient_profile';
const BASE64_CHARS =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

function getStorage() {
  try {
    const AsyncStorageMod = require('@react-native-async-storage/async-storage');
    return AsyncStorageMod?.default ?? AsyncStorageMod;
  } catch {
    return null;
  }
}

/**
 * Pure-JS Base64URL decoder compatible with Hermes (iOS/Android) and Node/Jest
 * without requiring global `atob` or `Buffer`.
 */
function decodeBase64UrlToString(segment: string): string | null {
  try {
    const normalized = segment.replace(/-/g, '+').replace(/_/g, '/');
    const padLen = (4 - (normalized.length % 4)) % 4;
    const padded = normalized + '='.repeat(padLen);
    const bytes: number[] = [];

    for (let i = 0; i < padded.length; i += 4) {
      const c1 = BASE64_CHARS.indexOf(padded[i]);
      const c2 = BASE64_CHARS.indexOf(padded[i + 1]);
      const c3 = padded[i + 2] === '=' ? -1 : BASE64_CHARS.indexOf(padded[i + 2]);
      const c4 = padded[i + 3] === '=' ? -1 : BASE64_CHARS.indexOf(padded[i + 3]);
      if (c1 < 0 || c2 < 0 || (padded[i + 2] !== '=' && c3 < 0) || (padded[i + 3] !== '=' && c4 < 0)) {
        return null;
      }
      bytes.push((c1 << 2) | (c2 >> 4));
      if (c3 >= 0) {
        bytes.push(((c2 & 15) << 4) | (c3 >> 2));
      }
      if (c4 >= 0) {
        bytes.push(((c3 & 3) << 6) | c4);
      }
    }

    let out = '';
    for (let i = 0; i < bytes.length; i++) {
      out += String.fromCharCode(bytes[i]);
    }
    return out;
  } catch {
    return null;
  }
}

export interface ParsedJwtPayload {
  sub?: unknown;
  role?: unknown;
  exp?: unknown;
  iat?: unknown;
}

/**
 * Parses a JWT payload segment without verifying signature (signature is always
 * verified server-side by FastAPI). Returns null if malformed.
 */
export function parseJwtPayload(token: string): ParsedJwtPayload | null {
  if (typeof token !== 'string') {
    return null;
  }
  const trimmed = token.trim();
  const parts = trimmed.split('.');
  if (parts.length !== 3 || !parts[0] || !parts[1] || !parts[2]) {
    return null;
  }
  const decoded = decodeBase64UrlToString(parts[1]);
  if (!decoded) {
    return null;
  }
  try {
    const parsed = JSON.parse(decoded);
    if (!parsed || typeof parsed !== 'object') {
      return null;
    }
    return parsed as ParsedJwtPayload;
  } catch {
    return null;
  }
}

/**
 * Checks whether a persisted patient JWT is structurally valid, has role `patient`,
 * and has not passed its `exp` timestamp (with a small clock-skew safety margin).
 */
export function isJwtStructurallyValidAndUnexpired(
  token: string,
  skewSeconds: number = 30,
  nowMs: number = Date.now(),
): boolean {
  const payload = parseJwtPayload(token);
  if (!payload) {
    return false;
  }
  if (payload.role !== 'patient') {
    return false;
  }
  if (typeof payload.sub !== 'string' || payload.sub.trim().length === 0) {
    return false;
  }
  if (typeof payload.exp !== 'number' || !Number.isFinite(payload.exp)) {
    return false;
  }
  const nowSec = Math.floor(nowMs / 1000);
  return payload.exp > nowSec + skewSeconds;
}

export interface LoginResponse {
  access_token: string;
  token_type: 'bearer';
  role: 'patient' | 'therapist';
  patient: PatientProfile;
}

export type SessionRestoreResult =
  | { status: 'none' }
  | { status: 'valid'; token: string; patient: PatientProfile }
  | { status: 'expired'; reason: string }
  | { status: 'unreachable'; errorMessage: string };

export class AuthenticationService {
  /**
   * Authenticates a patient against the FastAPI OAuth2/JWT endpoint (/api/v1/auth/login).
   * Enforces role-based access: only patient accounts are permitted in the patient mobile app.
   */
  public async loginPatient(
    email: string,
    password: string,
  ): Promise<LoginResponse> {
    // Clear any stale in-memory token before performing a fresh login request
    apiClient.setAccessToken(null);

    const response = await apiClient.request<LoginResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({
        email: email.trim().toLowerCase(),
        password,
      }),
    });

    if (response.role !== 'patient') {
      throw new Error(
        'Access denied: Physiotherapist accounts must use the web dashboard, not the patient mobile application.',
      );
    }

    if (
      !response.access_token ||
      !isJwtStructurallyValidAndUnexpired(response.access_token, 0)
    ) {
      throw new Error('Authentication server returned an invalid session token.');
    }

    apiClient.setAccessToken(response.access_token);
    await this.persistSession(response.access_token, response.patient);
    return response;
  }

  public async persistSession(
    token: string,
    patient: PatientProfile,
  ): Promise<void> {
    const storage = getStorage();
    if (storage && typeof storage.setItem === 'function') {
      try {
        await storage.setItem(AUTH_TOKEN_KEY, token);
        await storage.setItem(PATIENT_PROFILE_KEY, JSON.stringify(patient));
      } catch {
        // Best effort in test environments
      }
    }
  }

  /**
   * Loads persisted session credentials ONLY if the stored JWT is structurally valid
   * and locally unexpired. Automatically clears malformed or expired credentials.
   */
  public async loadPersistedSession(): Promise<{
    token: string;
    patient: PatientProfile;
  } | null> {
    const storage = getStorage();
    if (storage && typeof storage.getItem === 'function') {
      try {
        const token = await storage.getItem(AUTH_TOKEN_KEY);
        const patientRaw = await storage.getItem(PATIENT_PROFILE_KEY);
        if (!token && !patientRaw) {
          return null;
        }
        if (
          !token ||
          !patientRaw ||
          !isJwtStructurallyValidAndUnexpired(token)
        ) {
          apiClient.setAccessToken(null);
          await this.clearPersistedSession();
          return null;
        }
        const patient = JSON.parse(patientRaw) as PatientProfile;
        if (!patient || !patient.patient_id) {
          apiClient.setAccessToken(null);
          await this.clearPersistedSession();
          return null;
        }
        apiClient.setAccessToken(token);
        return { token, patient };
      } catch {
        apiClient.setAccessToken(null);
        await this.clearPersistedSession();
      }
    }
    return null;
  }

  /**
   * Validates any persisted JWT both locally (structure + expiration) AND against
   * the backend (`GET /api/v1/patients/me`) BEFORE treating the patient as authenticated.
   *
   * - Clears ONLY invalid/expired auth credentials (`@rehabiq/auth_token`, `@rehabiq/patient_profile`).
   * - Never deletes language preference or database records.
   */
  public async restoreValidatedSession(): Promise<SessionRestoreResult> {
    const storage = getStorage();
    if (!storage || typeof storage.getItem !== 'function') {
      return { status: 'none' };
    }

    let token: string | null = null;
    let patientRaw: string | null = null;
    try {
      token = await storage.getItem(AUTH_TOKEN_KEY);
      patientRaw = await storage.getItem(PATIENT_PROFILE_KEY);
    } catch {
      return { status: 'none' };
    }

    if (!token && !patientRaw) {
      return { status: 'none' };
    }

    if (!token || !isJwtStructurallyValidAndUnexpired(token)) {
      apiClient.setAccessToken(null);
      await this.clearPersistedSession();
      return {
        status: 'expired',
        reason: 'Stored authentication token is expired or malformed.',
      };
    }

    // Attach candidate token and verify signature + account status with FastAPI
    apiClient.setAccessToken(token);
    try {
      const freshProfile = await this.fetchCurrentPatientProfile();
      await this.persistSession(token, freshProfile);
      return {
        status: 'valid',
        token,
        patient: freshProfile,
      };
    } catch (err) {
      if (
        err instanceof ApiError &&
        (err.status === 401 || err.status === 403 || err.status === 404)
      ) {
        apiClient.setAccessToken(null);
        await this.clearPersistedSession();
        return {
          status: 'expired',
          reason: err.detail || 'Invalid or expired JWT token',
        };
      }

      // Transient network/timeout error: do not enter unverified dashboard; keep token
      // cleared in memory until user reconnects or signs in again
      apiClient.setAccessToken(null);
      return {
        status: 'unreachable',
        errorMessage:
          err instanceof Error
            ? err.message
            : 'Unable to verify session with backend server.',
      };
    }
  }

  public async clearPersistedSession(): Promise<void> {
    const storage = getStorage();
    if (storage && typeof storage.removeItem === 'function') {
      try {
        await storage.removeItem(AUTH_TOKEN_KEY);
        await storage.removeItem(PATIENT_PROFILE_KEY);
      } catch {
        // Fall through
      }
    }
  }

  public async fetchCurrentPatientProfile(): Promise<PatientProfile> {
    return apiClient.request<PatientProfile>('/patients/me', {
      method: 'GET',
    });
  }

  public async updatePreferredLanguage(
    language: SupportedLanguage,
  ): Promise<PatientProfile> {
    return apiClient.request<PatientProfile>('/patients/me/language', {
      method: 'PATCH',
      body: JSON.stringify({ preferred_language: language }),
    });
  }

  public async updatePatientProfile(updates: {
    full_name?: string;
    phone_number?: string;
    emergency_contact?: string;
    rehabilitation_goals?: string;
    preferred_language?: SupportedLanguage;
  }): Promise<PatientProfile> {
    const updated = await apiClient.request<PatientProfile>('/patients/me', {
      method: 'PATCH',
      body: JSON.stringify(updates),
    });
    const token = apiClient.getAccessToken();
    if (token) {
      await this.persistSession(token, updated);
    }
    return updated;
  }

  public async updatePatientCredentials(payload: {
    current_password: string;
    new_email?: string;
    new_password?: string;
    confirm_password?: string;
  }): Promise<{
    access_token: string;
    patient: PatientProfile;
    updated_fields: string[];
  }> {
    const res = await apiClient.request<{
      access_token: string;
      token_type: string;
      updated_fields: string[];
      patient: PatientProfile;
    }>('/patients/me/credentials', {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
    if (res.access_token) {
      apiClient.setAccessToken(res.access_token);
      await this.persistSession(res.access_token, res.patient);
    }
    return res;
  }

  public logout(): void {
    apiClient.setAccessToken(null);
    void this.clearPersistedSession();
  }
}

export const authService = new AuthenticationService();
