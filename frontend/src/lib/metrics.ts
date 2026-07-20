import type { AuditEventRecord, Decision, PolicyDecisionRecord } from "./types";

export const DECISION_ORDER = ["allow", "deny", "escalate"] as const;
export const SENSITIVITY_ORDER = ["public", "low", "medium", "high", "critical"];

export interface ToolUsage {
  tool: string;
  count: number;
  averageRisk: number;
  maxRisk: number;
}

export interface SensitivityDecisionCounts {
  sensitivity: string;
  allow: number;
  deny: number;
  escalate: number;
  other: number;
  total: number;
}

export interface OverviewMetrics {
  totalActions: number;
  decisionCounts: Record<string, number>;
  averageRiskScore: number;
  highRiskTools: ToolUsage[];
  decisionCountsBySensitivity: SensitivityDecisionCounts[];
}

export interface PolicyDecisionRow extends PolicyDecisionRecord {
  event_id: string;
  timestamp: string;
  tool: string;
  resource_sensitivity: string;
  risk_score: number;
}

export function summarizeAuditEvents(events: AuditEventRecord[]): OverviewMetrics {
  const decisionCounts: Record<string, number> = { allow: 0, deny: 0, escalate: 0 };
  const toolRisks = new Map<string, number[]>();
  const sensitivityCounts = new Map<string, SensitivityDecisionCounts>();

  for (const event of events) {
    decisionCounts[event.decision] = (decisionCounts[event.decision] ?? 0) + 1;

    if (event.risk_score >= 0.65) {
      const values = toolRisks.get(event.tool) ?? [];
      values.push(event.risk_score);
      toolRisks.set(event.tool, values);
    }

    const sensitivity = event.resource_sensitivity || "unknown";
    const counts = sensitivityCounts.get(sensitivity) ?? {
      sensitivity,
      allow: 0,
      deny: 0,
      escalate: 0,
      other: 0,
      total: 0,
    };
    if (event.decision === "allow" || event.decision === "deny" || event.decision === "escalate") {
      counts[event.decision] += 1;
    } else {
      counts.other += 1;
    }
    counts.total += 1;
    sensitivityCounts.set(sensitivity, counts);
  }

  const totalRisk = events.reduce((sum, event) => sum + safeNumber(event.risk_score), 0);
  const highRiskTools = Array.from(toolRisks.entries())
    .map(([tool, risks]) => ({
      tool,
      count: risks.length,
      averageRisk: average(risks),
      maxRisk: Math.max(...risks),
    }))
    .sort((a, b) => b.count - a.count || b.averageRisk - a.averageRisk || a.tool.localeCompare(b.tool))
    .slice(0, 6);

  return {
    totalActions: events.length,
    decisionCounts,
    averageRiskScore: events.length > 0 ? totalRisk / events.length : 0,
    highRiskTools,
    decisionCountsBySensitivity: sortSensitivityRows(Array.from(sensitivityCounts.values())),
  };
}

export function recentEvents(events: AuditEventRecord[], limit = 50): AuditEventRecord[] {
  return [...events]
    .sort((a, b) => Date.parse(b.timestamp) - Date.parse(a.timestamp))
    .slice(0, limit);
}

export function policyDecisionRows(events: AuditEventRecord[]): PolicyDecisionRow[] {
  return recentEvents(events, events.length).flatMap((event) =>
    (event.policy_decisions ?? []).map((decision) => ({
      ...decision,
      event_id: event.id,
      timestamp: event.timestamp,
      tool: event.tool,
      resource_sensitivity: event.resource_sensitivity,
      risk_score: event.risk_score,
    })),
  );
}

export function formatDecision(decision: Decision): string {
  return String(decision || "unknown");
}

export function formatNumber(value: number, digits = 0): string {
  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  }).format(value);
}

export function formatRisk(value: number): string {
  return safeNumber(value).toFixed(3);
}

export function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value || "unknown";
  }
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(date);
}

export function shortHash(value: string, length = 12): string {
  if (!value) {
    return "none";
  }
  return value.length > length ? `${value.slice(0, length)}...` : value;
}

function average(values: number[]): number {
  if (values.length === 0) {
    return 0;
  }
  return values.reduce((sum, value) => sum + safeNumber(value), 0) / values.length;
}

function safeNumber(value: number): number {
  return Number.isFinite(value) ? value : 0;
}

function sortSensitivityRows(rows: SensitivityDecisionCounts[]): SensitivityDecisionCounts[] {
  return rows.sort((a, b) => {
    const left = SENSITIVITY_ORDER.indexOf(a.sensitivity);
    const right = SENSITIVITY_ORDER.indexOf(b.sensitivity);
    const leftRank = left === -1 ? Number.MAX_SAFE_INTEGER : left;
    const rightRank = right === -1 ? Number.MAX_SAFE_INTEGER : right;
    return leftRank - rightRank || a.sensitivity.localeCompare(b.sensitivity);
  });
}
