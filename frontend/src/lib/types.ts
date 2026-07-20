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

export interface AuditEventsResponse {
  events: AuditEventRecord[];
}

export interface AuditVerification {
  valid: boolean;
  first_invalid_event_id?: string;
  total_events_verified: number;
  verification_duration_ms: number;
  errors?: string[];
  latest_hash?: string;
}
