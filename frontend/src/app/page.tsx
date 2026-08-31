import { MetricCard, Notice, PageHeader, RiskMeter } from "@/components/ui";
import { MAX_AUDIT_EVENT_LIMIT, fetchRecentAuditEvents, getGatewayBaseUrl } from "@/lib/gateway";
import { formatNumber, formatRisk, summarizeAuditEvents } from "@/lib/metrics";

// Overview aggregates a bounded recent window rather than the whole table.
const OVERVIEW_WINDOW = MAX_AUDIT_EVENT_LIMIT;

export default async function OverviewPage() {
  const result = await fetchRecentAuditEvents(OVERVIEW_WINDOW);
  const events = result.data?.events ?? [];
  const metrics = summarizeAuditEvents(events);

  return (
    <>
      <PageHeader
        eyebrow="Overview"
        title="Runtime Actions"
        actions={<span>Gateway: {getGatewayBaseUrl()}</span>}
      />

      {result.error ? <Notice tone="danger">Gateway unavailable: {result.error}</Notice> : null}

      <div className="metric-grid">
        <MetricCard
          label="Total actions"
          value={formatNumber(metrics.totalActions)}
          detail={`most recent ${formatNumber(OVERVIEW_WINDOW)} audit events`}
        />
        <MetricCard label="Allowed" value={formatNumber(metrics.decisionCounts.allow ?? 0)} tone="allow" />
        <MetricCard label="Denied" value={formatNumber(metrics.decisionCounts.deny ?? 0)} tone="deny" />
        <MetricCard label="Escalated" value={formatNumber(metrics.decisionCounts.escalate ?? 0)} tone="escalate" />
        <MetricCard label="Average risk" value={formatRisk(metrics.averageRiskScore)} detail="0.000 to 1.000" />
      </div>

      <div className="panel-grid">
        <section className="panel">
          <div className="panel-header">
            <h2>High-Risk Tool Usage</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Tool</th>
                  <th>Count</th>
                  <th>Avg Risk</th>
                  <th>Max Risk</th>
                </tr>
              </thead>
              <tbody>
                {metrics.highRiskTools.map((tool) => (
                  <tr key={tool.tool}>
                    <td>{tool.tool}</td>
                    <td>{formatNumber(tool.count)}</td>
                    <td><RiskMeter value={tool.averageRisk} /></td>
                    <td>{formatRisk(tool.maxRisk)}</td>
                  </tr>
                ))}
                {metrics.highRiskTools.length === 0 ? (
                  <tr>
                    <td colSpan={4}>No high-risk tool usage returned.</td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2>Decisions By Sensitivity</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Sensitivity</th>
                  <th>Total</th>
                  <th>Allow</th>
                  <th>Deny</th>
                  <th>Escalate</th>
                </tr>
              </thead>
              <tbody>
                {metrics.decisionCountsBySensitivity.map((row) => (
                  <tr key={row.sensitivity}>
                    <td>{row.sensitivity}</td>
                    <td>{formatNumber(row.total)}</td>
                    <td>{formatNumber(row.allow)}</td>
                    <td>{formatNumber(row.deny)}</td>
                    <td>{formatNumber(row.escalate)}</td>
                  </tr>
                ))}
                {metrics.decisionCountsBySensitivity.length === 0 ? (
                  <tr>
                    <td colSpan={5}>No sensitivity counts returned.</td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </>
  );
}
