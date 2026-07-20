import { EmptyState, HashValue, Notice, PageHeader } from "@/components/ui";
import { fetchAuditVerification, getGatewayBaseUrl } from "@/lib/gateway";

export default async function IntegrityPage() {
  const result = await fetchAuditVerification();
  const verification = result.data;

  return (
    <>
      <PageHeader
        eyebrow="Integrity Verification"
        title="Audit Chain"
        actions={<span>Gateway: {getGatewayBaseUrl()}</span>}
      />

      {result.error ? <Notice tone="danger">Gateway unavailable: {result.error}</Notice> : null}
      {!verification ? <EmptyState>No verification result returned.</EmptyState> : null}

      {verification ? (
        <div className="panel-grid">
          <section className="panel">
            <div className="panel-body">
              <div className={`integrity-status ${verification.valid ? "integrity-valid" : "integrity-invalid"}`}>
                <span className="integrity-dot" />
                <div>
                  <strong>{verification.valid ? "Valid" : "Invalid"}</strong>
                  <span>{verification.valid ? "hash chain verified" : "tampering detected"}</span>
                </div>
              </div>
            </div>
          </section>

          <section className="panel">
            <div className="panel-body">
              <dl className="stat-list">
                <div>
                  <dt>Total events verified</dt>
                  <dd>{verification.total_events_verified}</dd>
                </div>
                <div>
                  <dt>Verification duration</dt>
                  <dd>{verification.verification_duration_ms} ms</dd>
                </div>
                <div>
                  <dt>First invalid event</dt>
                  <dd>{verification.first_invalid_event_id ? <HashValue value={verification.first_invalid_event_id} /> : "none"}</dd>
                </div>
                <div>
                  <dt>Latest hash</dt>
                  <dd>{verification.latest_hash ? <HashValue value={verification.latest_hash} /> : "none"}</dd>
                </div>
              </dl>
            </div>
          </section>

          {verification.errors && verification.errors.length > 0 ? (
            <section className="panel">
              <div className="panel-header">
                <h2>Verification Errors</h2>
              </div>
              <div className="panel-body">
                <ul className="reason-list">
                  {verification.errors.map((error) => (
                    <li key={error}>{error}</li>
                  ))}
                </ul>
              </div>
            </section>
          ) : null}
        </div>
      ) : null}
    </>
  );
}
