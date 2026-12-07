export const ANDROID_EMULATOR_API_BASE_URL = 'http://10.0.2.2:8000/api/v1';
export const LOCALHOST_API_BASE_URL = 'http://127.0.0.1:8000/api/v1';
export const PHYSICAL_DEVICE_LAN_API_BASE_URL =
  'http://10.25.132.95:8000/api/v1';

const API_BASE_URL_STORAGE_KEY = '@rehabiq/backend_base_url';

export function detectRuntimePlatformOs(): string {
  try {
    const rn = require('react-native');
    if (rn?.Platform?.OS && typeof rn.Platform.OS === 'string') {
      return rn.Platform.OS;
    }
  } catch {
    // Headless Node/Jest environment
  }
  return 'host';
}

export function getDefaultApiBaseUrl(
  platformOs: string = detectRuntimePlatformOs(),
): string {
  if (platformOs === 'android') {
    return ANDROID_EMULATOR_API_BASE_URL;
  }

  if (platformOs === 'ios') {
    try {
      const rn = require('react-native');
      if (!rn?.Platform?.constants?.isTesting) {
        const scriptUrl: unknown = rn?.NativeModules?.SourceCode?.scriptURL;
        if (typeof scriptUrl === 'string') {
          const match = scriptUrl.match(/^https?:\/\/(\d{1,3}(?:\.\d{1,3}){3})(?::\d+)?\//);
          const hostIp = match?.[1];
          if (hostIp && hostIp !== '127.0.0.1' && hostIp !== '0.0.0.0') {
            return `http://${hostIp}:8000/api/v1`;
          }
        }
      }
    } catch {
      // Fall back to the configured physical-device address.
    }
    return PHYSICAL_DEVICE_LAN_API_BASE_URL;
  }

  return LOCALHOST_API_BASE_URL;
}

export class ApiError extends Error {
  public status: number;
  public detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

export class RehabIQApiClient {
  private baseUrl: string = getDefaultApiBaseUrl();
  private accessToken: string | null = null;
  private onUnauthorizedHandler: ((detail: string) => void) | null = null;
  private initializationPromise: Promise<void> | null = null;

  public initialize(): Promise<void> {
    if (!this.initializationPromise) {
      this.initializationPromise = (async () => {
        try {
          const AsyncStorageMod = require('@react-native-async-storage/async-storage');
          const storage = AsyncStorageMod?.default ?? AsyncStorageMod;
          const savedUrl = await storage?.getItem?.(API_BASE_URL_STORAGE_KEY);

          if (typeof savedUrl === 'string' && /^https?:\/\/\S+$/i.test(savedUrl.trim())) {
            this.baseUrl = savedUrl.trim().replace(/\/+$/, '');
          }
        } catch {
          // Retain platform default if storage is unavailable.
        }
      })();
    }
    return this.initializationPromise;
  }

  public setBaseUrl(url: string): void {
    this.baseUrl = url.trim().replace(/\/+$/, '');
  }

  public async persistBaseUrl(): Promise<void> {
    try {
      const AsyncStorageMod = require('@react-native-async-storage/async-storage');
      const storage = AsyncStorageMod?.default ?? AsyncStorageMod;
      if (typeof storage?.setItem === 'function') {
        await storage.setItem(API_BASE_URL_STORAGE_KEY, this.baseUrl);
      }
    } catch {
      // Best effort in environments without persistent storage.
    }
  }

  public getBaseUrl(): string {
    return this.baseUrl;
  }

  public setAccessToken(token: string | null): void {
    this.accessToken = token;
  }

  public getAccessToken(): string | null {
    return this.accessToken;
  }

  public setUnauthorizedHandler(
    handler: ((detail: string) => void) | null,
  ): void {
    this.onUnauthorizedHandler = handler;
  }

  public async request<T>(
    path: string,
    options: RequestInit & { timeoutMs?: number } = {},
  ): Promise<T> {
    const { timeoutMs = 12000, ...fetchOptions } = options;
    const headers: Record<string, string> = {
      Accept: 'application/json',
      ...(fetchOptions.headers as Record<string, string>),
    };

    if (!(fetchOptions.body instanceof FormData) && !headers['Content-Type']) {
      headers['Content-Type'] = 'application/json';
    }

    const hadAuthToken = Boolean(this.accessToken);
    const normalizedPath = path.startsWith('/') ? path : `/${path}`;
    const isAuthLoginPath =
      normalizedPath === '/auth/login' ||
      normalizedPath.startsWith('/auth/login?');

    if (this.accessToken) {
      headers.Authorization = `Bearer ${this.accessToken}`;
    }

    const url = `${this.baseUrl}${normalizedPath}`;

    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    const signal = controller ? controller.signal : undefined;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;

    let response: Response;
    try {
      response = await fetch(url, {
        ...fetchOptions,
        headers,
        signal,
      });
    } catch (err: any) {
      if (err?.name === 'AbortError') {
        throw new ApiError(
          408,
          `Connection timed out (${Math.round(timeoutMs / 1000)}s) connecting to ${this.baseUrl}. Check that the backend is running and reachable on Wi-Fi.`,
        );
      }
      const rawMsg = err?.message || String(err);
      if (rawMsg.includes('Network request failed') || rawMsg.includes('Failed to fetch')) {
        throw new ApiError(
          0,
          `Cannot connect to backend server at ${this.baseUrl}. Please check your Wi-Fi network connection and server settings.`,
        );
      }
      throw err;
    } finally {
      if (timer) {
        clearTimeout(timer);
      }
    }

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const errJson = await response.json();
        detail = errJson.detail || errJson.message || detail;
      } catch {
        // Ignore JSON parse failure
      }

      if (response.status === 401 && hadAuthToken && !isAuthLoginPath) {
        // Immediately drop invalid/expired token in memory so concurrent or follow-up
        // calls cannot keep sending dead credentials, then notify session handler once.
        this.accessToken = null;
        this.onUnauthorizedHandler?.(detail);
      }

      throw new ApiError(response.status, detail);
    }

    return (await response.json()) as T;
  }

  public async get<T>(path: string): Promise<T> {
    return this.request<T>(path, { method: 'GET' });
  }

  public async post<T>(path: string, body?: any): Promise<T> {
    return this.request<T>(path, {
      method: 'POST',
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  }
}

export const apiClient = new RehabIQApiClient();
