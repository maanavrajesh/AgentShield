import type { AuditEventsResponse, AuditVerification } from "./types";

export type GatewayResult<T> =
  | { data: T; error: null }
  | { data: null; error: string };

const DEFAULT_GATEWAY_URL = "http://localhost:18080";
const REQUEST_TIMEOUT_MS = 5000;

export function getGatewayBaseUrl(): string {
  return (process.env.AGENTSHIELD_GATEWAY_URL ?? DEFAULT_GATEWAY_URL).replace(/\/$/, "");
}

export async function fetchGateway<T>(path: string): Promise<GatewayResult<T>> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(`${getGatewayBaseUrl()}${path}`, {
      cache: "no-store",
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });

    if (!response.ok) {
      return { data: null, error: `Gateway returned HTTP ${response.status}` };
    }

    return { data: (await response.json()) as T, error: null };
  } catch (error) {
    const message = error instanceof Error ? error.message : "unknown gateway error";
    return { data: null, error: message };
  } finally {
    clearTimeout(timeout);
  }
}

export function fetchAuditEvents(): Promise<GatewayResult<AuditEventsResponse>> {
  return fetchGateway<AuditEventsResponse>("/v1/audit/events");
}

export function fetchAuditVerification(): Promise<GatewayResult<AuditVerification>> {
  return fetchGateway<AuditVerification>("/v1/audit/verify");
}
