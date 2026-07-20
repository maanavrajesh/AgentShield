import { DecisionBadge, EmptyState, HashValue, Notice, PageHeader, RiskMeter } from "@/components/ui";
import { fetchAuditEvents, getGatewayBaseUrl } from "@/lib/gateway";
import { formatDate, recentEvents } from "@/lib/metrics";

export default async function AuditEventsPage() {
  const result = await fetchAuditEvents();
  const events = recentEvents(result.data?.events ?? [], 100);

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
