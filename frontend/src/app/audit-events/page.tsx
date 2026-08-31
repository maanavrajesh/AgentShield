import { DecisionBadge, EmptyState, HashValue, Notice, PageHeader, RiskMeter } from "@/components/ui";
import { DEFAULT_AUDIT_EVENT_LIMIT, fetchRecentAuditEvents, getGatewayBaseUrl } from "@/lib/gateway";
import { formatDate, formatNumber } from "@/lib/metrics";

const PAGE_SIZE = DEFAULT_AUDIT_EVENT_LIMIT;

export default async function AuditEventsPage() {
  // One bounded page from the head of the chain, newest first, not the whole
  // audit table. The gateway already sorted and limited it, so the rows are
  // rendered in the order it returned them: chain order is authoritative here,
  // and re-sorting on the client-supplied `timestamp` could disagree with it.
  const result = await fetchRecentAuditEvents(PAGE_SIZE);
  const events = result.data?.events ?? [];

  return (
    <>
      <PageHeader
        eyebrow="Audit Events"
        title="Recent Events"
        actions={<span>Gateway: {getGatewayBaseUrl()}</span>}
      />

      {result.error ? <Notice tone="danger">Gateway unavailable: {result.error}</Notice> : null}
      {events.length === 0 ? <EmptyState>No audit events returned.</EmptyState> : null}

      {events.length > 0 ? (
        <section className="panel">
          <div className="panel-header">
            <h2>Newest {formatNumber(events.length)} events</h2>
            <span>page size {formatNumber(PAGE_SIZE)}</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Decision</th>
                  <th>Risk</th>
                  <th>User Role</th>
                  <th>Agent Role</th>
                  <th>Tool</th>
                  <th>Action</th>
                  <th>Sensitivity</th>
                  <th>User Hash</th>
                  <th>Resource Hash</th>
                </tr>
              </thead>
              <tbody>
                {events.map((event) => (
                  <tr key={event.id}>
                    <td>{formatDate(event.timestamp)}</td>
                    <td><DecisionBadge decision={event.decision} /></td>
                    <td><RiskMeter value={event.risk_score} /></td>
                    <td>{event.user_role}</td>
                    <td>{event.agent_role}</td>
                    <td>{event.tool}</td>
                    <td>{event.action}</td>
                    <td>{event.resource_sensitivity}</td>
                    <td><HashValue value={event.user_id_hash} /></td>
                    <td><HashValue value={event.resource_hash} /></td>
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
