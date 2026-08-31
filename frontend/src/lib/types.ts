export type Decision = "allow" | "deny" | "escalate" | string;

export interface PolicyDecisionRecord {
  policy_id: string;
  decision: Decision;
  reason: string;
}

export interface AuditEventRecord {
  id: string;
  timestamp: string;
  agent_id_hash: string;
  user_id_hash: string;
  user_role: string;
  agent_role: string;
  tool: string;
  resource_hash: string;
  resource_sensitivity: string;
  action: string;
  risk_score: number;
  decision: Decision;
  reasons: string[];
  policy_decisions?: PolicyDecisionRecord[];
  previous_hash: string;
  event_hash: string;
}

/**
 * Sort direction of an audit-events page.
 *
 * - `asc` (the gateway default) walks the chain oldest first, for exports and
 *   chain traversal.
 * - `desc` starts at the head and walks backwards, newest first, which is what
 *   every dashboard view wants.
 *
 * Any other value is rejected by the gateway with HTTP 400.
 */
export type AuditEventsOrder = "asc" | "desc";

/** Query accepted by `GET /v1/audit/events?limit=&cursor=&order=`. */
export interface AuditEventsQuery {
  /** Maximum events to return in this page. Clamped client-side before sending. */
  limit?: number;
  /**
   * Opaque cursor from a previous response's `next_cursor`. Treat it as a
   * token: feed it back verbatim, never do arithmetic on it.
   */
  cursor?: string | null;
  /** Sort direction. Omitted means the gateway default, `asc`. */
  order?: AuditEventsOrder;
}

export interface AuditEventsResponse {
  events: AuditEventRecord[];
  /**
   * Opaque cursor for the next page in the same direction; empty string or
   * absent on the last page. Pass it straight back as `cursor`.
   */
  next_cursor?: string | null;
  /** Exact in both directions: true when more events remain beyond this page. */
  has_more?: boolean;
  /** The order the gateway actually applied, echoed back. */
  order?: AuditEventsOrder;
}

export interface AuditVerification {
  valid: boolean;
  first_invalid_event_id?: string;
  total_events_verified: number;
  verification_duration_ms: number;
  errors?: string[];
  latest_hash?: string;
}
