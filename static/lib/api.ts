import type {
  AuthUser,
  BackendMessage,
  BackendThread,
  KnowledgeDeleteResponse,
  KnowledgeReindexResponse,
  KnowledgeSource,
  KnowledgeUploadResponse,
  TokenResponse,
} from "@/lib/types";

const TOKEN_KEY = "deep-researcher-auth-token";
const USER_KEY = "deep-researcher-auth-user";
const ACCESS_CODE_KEY = "deep-researcher-access-code";

export function getAccessCode(): string {
  if (typeof window === "undefined") return "";
  return window.localStorage.getItem(ACCESS_CODE_KEY) ?? "";
}

export function setAccessCode(code: string): void {
  window.localStorage.setItem(ACCESS_CODE_KEY, code);
}

export function removeAccessCode(): void {
  window.localStorage.removeItem(ACCESS_CODE_KEY);
}

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string, user: AuthUser): void {
  window.localStorage.setItem(TOKEN_KEY, token);
  window.localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function removeToken(): void {
  window.localStorage.removeItem(TOKEN_KEY);
  window.localStorage.removeItem(USER_KEY);
}

export function getStoredUser(): AuthUser | null {
  if (typeof window === "undefined") return null;
  const raw = window.localStorage.getItem(USER_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as AuthUser;
  } catch {
    return null;
  }
}

// ─── Base fetch helper ────────────────────────────────────────────────────────

const backendBase = (): string =>
  (process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000").replace(/\/$/, "");

async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
  withAuth = false,
): Promise<T> {
  const isFormData = typeof FormData !== "undefined" && options.body instanceof FormData;
  const headers: Record<string, string> = {
    ...(isFormData ? {} : { "Content-Type": "application/json" }),
    ...(options.headers as Record<string, string>),
  };

  if (withAuth) {
    const token = getToken();
    if (token) headers["Authorization"] = `Bearer ${token}`;
  }

  const res = await fetch(`${backendBase()}${path}`, { ...options, headers });

  if (!res.ok) {
    let detail = res.statusText;
    try {
      const json = await res.json();
      detail = json.detail ?? detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  // 204 No Content
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

// ─── Auth API ─────────────────────────────────────────────────────────────────

export async function register(
  username: string,
  password: string,
): Promise<TokenResponse> {
  return apiFetch<TokenResponse>("/auth/register", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
}

export async function login(
  username: string,
  password: string,
): Promise<TokenResponse> {
  return apiFetch<TokenResponse>("/auth/login", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
}

export async function fetchMe(): Promise<AuthUser> {
  return apiFetch<AuthUser>("/auth/me", {}, true);
}

// ─── Thread API ───────────────────────────────────────────────────────────────

export async function fetchThreads(): Promise<BackendThread[]> {
  return apiFetch<BackendThread[]>("/threads", {}, true);
}

export async function fetchThreadMessages(
  threadId: string,
): Promise<BackendMessage[]> {
  return apiFetch<BackendMessage[]>(`/threads/${threadId}/messages`, {}, true);
}

export async function deleteThread(threadId: string): Promise<void> {
  return apiFetch<void>(`/threads/${threadId}`, { method: "DELETE" }, true);
}

// ─── Knowledge API ──────────────────────────────────────────────────────────

export async function fetchKnowledgeSources(): Promise<KnowledgeSource[]> {
  return apiFetch<KnowledgeSource[]>("/knowledge/sources", {}, true);
}

export async function rebuildKnowledgeIndex(): Promise<KnowledgeReindexResponse> {
  return apiFetch<KnowledgeReindexResponse>("/knowledge/reindex", { method: "POST" }, true);
}

export async function uploadKnowledgeFile(file: File): Promise<KnowledgeUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return apiFetch<KnowledgeUploadResponse>(
    "/knowledge/upload",
    {
      method: "POST",
      body: formData,
    },
    true,
  );
}

export async function replaceKnowledgeFile(
  sourceId: string,
  file: File,
): Promise<KnowledgeUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return apiFetch<KnowledgeUploadResponse>(
    `/knowledge/replace/${sourceId}`,
    {
      method: "POST",
      body: formData,
    },
    true,
  );
}

export async function deleteKnowledgeSource(
  sourceId: string,
): Promise<KnowledgeDeleteResponse> {
  return apiFetch<KnowledgeDeleteResponse>(
    `/knowledge/sources/${sourceId}`,
    { method: "DELETE" },
    true,
  );
}
