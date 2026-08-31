import type { AuditEventsQuery, AuditEventsResponse, AuditVerification } from "./types";

export type GatewayResult<T> =
  | { data: T; error: null }
  | { data: null; error: string };

const DEFAULT_GATEWAY_URL = "http://localhost:18080";
const REQUEST_TIMEOUT_MS = 5000;

/** Page size used when a caller does not ask for a specific one. */
export const DEFAULT_AUDIT_EVENT_LIMIT = 100;

/** Upper bound the dashboard will ever request in a single page. */
export const MAX_AUDIT_EVENT_LIMIT = 500;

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

function normalizeLimit(limit: number | undefined): number {
  if (limit === undefined || !Number.isFinite(limit)) {
    return DEFAULT_AUDIT_EVENT_LIMIT;
  }
  return Math.min(MAX_AUDIT_EVENT_LIMIT, Math.max(1, Math.trunc(limit)));
}

/**
 * Builds the paginated audit-events path. Exported so the value can be
 * asserted without performing a network call.
 */
export function auditEventsPath(query: AuditEventsQuery = {}): string {
  const params = new URLSearchParams({ limit: String(normalizeLimit(query.limit)) });
  if (query.cursor) {
    params.set("cursor", query.cursor);
  }
  if (query.order) {
    params.set("order", query.order);
  }
  return `/v1/audit/events?${params.toString()}`;
}

/**
 * Fetches one page of audit events.
 *
 * The gateway returns `{events, next_cursor, has_more, order}`. To walk to the
 * next page in the same direction, pass `next_cursor` straight back as
 * `cursor` — it is an opaque token, not a number to compute with.
 */
export function fetchAuditEvents(
  query: AuditEventsQuery = {},
): Promise<GatewayResult<AuditEventsResponse>> {
  return fetchGateway<AuditEventsResponse>(auditEventsPath(query));
}

/**
 * Fetches the newest `limit` audit events: one request, `order=desc`, no
 * cursor, so the gateway starts at the head and walks backwards. Events arrive
 * newest first and `has_more` is exact.
 */
export function fetchRecentAuditEvents(
  limit: number = DEFAULT_AUDIT_EVENT_LIMIT,
): Promise<GatewayResult<AuditEventsResponse>> {
  return fetchAuditEvents({ limit, order: "desc" });
}

export function fetchAuditVerification(): Promise<GatewayResult<AuditVerification>> {
  return fetchGateway<AuditVerification>("/v1/audit/verify");
}
