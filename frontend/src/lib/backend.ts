/**
 * Centralized backend API client.
 *
 * Reads the backend base URL from the VITE_API_URL environment variable
 * (set in frontend/.env). Falls back to http://localhost:8000 for local dev.
 */

const API_BASE_URL: string =
  (import.meta as Record<string, Record<string, string>>).env?.VITE_API_URL ??
  "http://localhost:8000";

export interface HealthResponse {
  status: string;
  message: string;
}

/**
 * Check if the backend is reachable by calling GET /api/health.
 * Returns the health payload on success, or null if the request fails.
 */
export async function checkHealth(): Promise<HealthResponse | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
    });
    if (!res.ok) return null;
    return (await res.json()) as HealthResponse;
  } catch {
    return null;
  }
}

/** Expose the resolved base URL for other modules to reuse. */
export { API_BASE_URL };
