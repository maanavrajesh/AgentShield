import type { ReactNode } from "react";

import { formatRisk, shortHash } from "@/lib/metrics";

interface PageHeaderProps {
  title: string;
  eyebrow?: string;
  actions?: ReactNode;
}

export function PageHeader({ title, eyebrow, actions }: PageHeaderProps) {
  return (
    <div className="page-header">
      <div>
        {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
        <h1>{title}</h1>
      </div>
      {actions ? <div className="page-actions">{actions}</div> : null}
    </div>
  );
}

interface MetricCardProps {
  label: string;
  value: string | number;
  detail?: string;
  tone?: "neutral" | "allow" | "deny" | "escalate";
}

export function MetricCard({ label, value, detail, tone = "neutral" }: MetricCardProps) {
  return (
    <section className={`metric-card metric-${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
      {detail ? <small>{detail}</small> : null}
    </section>
  );
}

export function DecisionBadge({ decision }: { decision: string }) {
  const normalized = normalizeDecision(decision);
  return <span className={`decision-badge decision-${normalized}`}>{decision || "unknown"}</span>;
}

export function RiskMeter({ value }: { value: number }) {
  const bounded = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
  return (
    <div className="risk-meter" aria-label={`Risk score ${formatRisk(bounded)}`}>
      <span style={{ width: `${bounded * 100}%` }} />
      <strong>{formatRisk(bounded)}</strong>
    </div>
  );
}

export function HashValue({ value }: { value: string }) {
  return <code title={value}>{shortHash(value)}</code>;
}

export function Notice({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "danger" }) {
  return <div className={`notice notice-${tone}`}>{children}</div>;
}

export function EmptyState({ children }: { children: ReactNode }) {
  return <div className="empty-state">{children}</div>;
}

function normalizeDecision(decision: string): string {
  if (decision === "allow" || decision === "deny" || decision === "escalate") {
    return decision;
  }
  return "unknown";
}
