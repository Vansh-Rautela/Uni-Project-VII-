/** Typed client for the backend. Base URL comes from VITE_API_URL. */

const BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export type ComponentStatus = "ok" | "degraded" | "down";

export interface HealthComponent {
  status: ComponentStatus;
  detail: string | null;
  info: Record<string, unknown>;
}

export interface Health {
  status: ComponentStatus;
  version: string;
  components: Record<string, HealthComponent>;
}

export class ApiError extends Error {
  readonly status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function get<T>(path: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`);
  } catch {
    throw new ApiError(`Can't reach the API at ${BASE}. Is it running? (make api)`);
  }
  if (!response.ok) {
    throw new ApiError(`${path} returned ${response.status}`, response.status);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => get<Health>("/health"),
};
