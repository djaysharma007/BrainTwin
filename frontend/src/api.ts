import type {
  ConnectivityResponse,
  ReportResponse,
  SimulateResponse,
  SubjectsResponse,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://127.0.0.1:8000";

async function parseError(res: Response): Promise<string> {
  const text = await res.text();
  if (!text) {
    return `HTTP ${res.status} ${res.statusText}`;
  }
  try {
    const parsed = JSON.parse(text) as { detail?: unknown };
    if (typeof parsed.detail === "string") {
      return parsed.detail;
    }
    return `HTTP ${res.status}: ${text}`;
  } catch {
    return `HTTP ${res.status}: ${text}`;
  }
}

export async function fetchSubjects(): Promise<SubjectsResponse> {
  const res = await fetch(`${API_BASE}/subjects`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as SubjectsResponse;
}

export async function fetchConnectivity(subjectId: string): Promise<ConnectivityResponse> {
  const res = await fetch(`${API_BASE}/subjects/${encodeURIComponent(subjectId)}/connectivity`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as ConnectivityResponse;
}

export async function runSimulation(subjectId: string, alpha: number): Promise<SimulateResponse> {
  const res = await fetch(`${API_BASE}/subjects/${encodeURIComponent(subjectId)}/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ alpha }),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as SimulateResponse;
}

export async function fetchReport(): Promise<ReportResponse> {
  const res = await fetch(`${API_BASE}/report`);
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as ReportResponse;
}
