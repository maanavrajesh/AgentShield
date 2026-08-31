package audit

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

// BenchmarkVerifyChainRecords measures pure in-memory chain verification --
// canonical JSON encoding plus SHA-256 recomputation, no database. This is the
// operation the README's events-per-second claim describes.
func BenchmarkVerifyChainRecords(b *testing.B) {
	for _, size := range []int{1_000, 10_000, 100_000} {
		b.Run(fmt.Sprintf("%dk_records", size/1000), func(b *testing.B) {
			events := buildChain(size, allV2)

			b.ReportAllocs()
			b.ResetTimer()
			for iteration := 0; iteration < b.N; iteration++ {
				verification := VerifyAuditChainRecords(events)
				if !verification.Valid {
					b.Fatalf("benchmark chain must verify: %v", verification.Errors)
				}
			}
			b.StopTimer()

			eventsPerSecond := float64(size) * float64(b.N) / b.Elapsed().Seconds()
			b.ReportMetric(eventsPerSecond, "events/sec")
		})
	}
}

// BenchmarkComputeEventHash isolates the per-event cost that drives the
// verification throughput above.
func BenchmarkComputeEventHash(b *testing.B) {
	record := addProvenance(buildRecord(0, types.ChainSchemaVersionV2), 0)

	b.ReportAllocs()
	b.ResetTimer()
	for iteration := 0; iteration < b.N; iteration++ {
		_ = ComputeEventHash(record)
	}
}

// BenchmarkInsertAuditEvent measures real inserts against Postgres at rising
// concurrency. Every insert serializes on one global advisory lock
// (pg_advisory_xact_lock in InsertAuditEvent), so throughput is expected to
// flatten rather than scale: this benchmark exists to measure that ceiling
// honestly, not to hide it.
func BenchmarkInsertAuditEvent(b *testing.B) {
	pool := testPool(b)
	if pool == nil {
		return
	}
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	for _, concurrency := range []int{1, 8, 32} {
		b.Run(fmt.Sprintf("concurrency_%d", concurrency), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()

			work := make(chan int, b.N)
			for index := 0; index < b.N; index++ {
				work <- index
			}
			close(work)

			var waitGroup sync.WaitGroup
			errs := make(chan error, concurrency)
			for worker := 0; worker < concurrency; worker++ {
				waitGroup.Add(1)
				go func() {
					defer waitGroup.Done()
					for index := range work {
						if _, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionEscalate)); err != nil {
							select {
							case errs <- err:
							default:
							}
							return
						}
					}
				}()
			}
			waitGroup.Wait()
			b.StopTimer()

			select {
			case err := <-errs:
				b.Fatalf("insert audit event: %v", err)
			default:
			}

			b.ReportMetric(float64(b.N)/b.Elapsed().Seconds(), "inserts/sec")
		})
	}
}
