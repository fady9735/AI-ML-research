export type Coefficients = { CL: number; CD: number; CM: number; 'CL/CD'?: number };
export type Design = { m: number; p: number; t: number; alpha: number; reynolds: number };
export type Requirements = { min_cl: number; min_thickness: number; max_abs_cm: number | null };
export type AircraftProfile = { id: string; name: string; purpose: string; limitation: string;
  design: Design; requirements: Requirements; objective: string; scope: string; mach: number };
export type Job = {
  id: string; kind: 'evaluate' | 'generate' | 'train' | 'optimise';
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  inputs: Record<string, unknown>; result: Record<string, unknown> | null;
  error: string | null; progress: number; message: string;
  created_at: string; updated_at: string; cancel_requested: boolean;
};
export type Overview = {
  access_role: 'admin' | 'viewer';
  dataset: { total: number; successful: number; failures: number };
  model: { ready: boolean; selected: string | null; test: Record<string, { mae: number; rmse: number }> | null; trained_rows: number | null };
  solver_ready: boolean; recent_jobs: Job[];
};

export async function api<T>(path: string, token = '', init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { ...(init.body ? { 'Content-Type': 'application/json' } : {}) };
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetch(`/api/v1${path}`, { ...init, headers: { ...headers, ...init.headers }, cache: 'no-store' });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { const body = await response.json(); message = typeof body.detail === 'string' ? body.detail : Array.isArray(body.detail) ? body.detail.map((item: {loc?: string[];msg?: string}) => `${item.loc?.slice(1).join('.') || 'Inputs'}: ${item.msg || 'invalid value'}`).join('; ') : message; } catch { /* Keep status. */ }
    const error = new Error(message) as Error & { status: number };
    error.status = response.status;
    throw error;
  }
  const type = response.headers.get('content-type') || '';
  return (type.includes('application/json') ? await response.json() : await response.text()) as T;
}

export async function download(path: string, filename: string, token = '') {
  const response = await fetch(`/api/v1${path}`, { headers: token ? { Authorization: `Bearer ${token}` } : {} });
  if (!response.ok) throw new Error(`Download failed (${response.status})`);
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const DEFAULT_DESIGN: Design = { m: 0.02, p: 0.4, t: 0.12, alpha: 4, reynolds: 500000 };
export const formatNumber = (value: number, digits = 2) => value.toLocaleString(undefined, { maximumFractionDigits: digits });
