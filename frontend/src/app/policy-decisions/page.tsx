import { DecisionBadge, EmptyState, Notice, PageHeader, RiskMeter } from "@/components/ui";
import { MAX_AUDIT_EVENT_LIMIT, fetchRecentAuditEvents, getGatewayBaseUrl } from "@/lib/gateway";
import { formatDate, policyDecisionRows, shortHash } from "@/lib/metrics";

// Policy rows are derived from a bounded recent window of audit events.
const POLICY_WINDOW = MAX_AUDIT_EVENT_LIMIT;

export default async function PolicyDecisionsPage() {
  const result = await fetchRecentAuditEvents(POLICY_WINDOW);
  const rows = policyDecisionRows(result.data?.events ?? []);

  return (
    <>
      <PageHeader
        eyebrow="Policy Decisions"
        title="Matched Rules"
        actions={<span>Gateway: {getGatewayBaseUrl()}</span>}
      />

      {result.error ? <Notice tone="danger">Gateway unavailable: {result.error}</Notice> : null}
      {rows.length === 0 ? <EmptyState>No policy decisions returned.</EmptyState> : null}

      {rows.length > 0 ? (
        <section className="panel">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Event</th>
                  <th>Policy</th>
                  <th>Decision</th>
                  <th>Tool</th>
                  <th>Sensitivity</th>
                  <th>Risk</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row, index) => (
                  <tr key={`${row.event_id}-${row.policy_id}-${index}`}>
                    <td>{formatDate(row.timestamp)}</td>
                    <td><code title={row.event_id}>{shortHash(row.event_id)}</code></td>
                    <td><code>{row.policy_id}</code></td>
                    <td><DecisionBadge decision={row.decision} /></td>
                    <td>{row.tool}</td>
                    <td>{row.resource_sensitivity}</td>
                    <td><RiskMeter value={row.risk_score} /></td>
                    <td>{row.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
    </>
  );
}
