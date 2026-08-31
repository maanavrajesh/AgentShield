# Threat Model and Known Limits

This document states what AgentShield's controls actually cover and — more
importantly — what they do not. Where a control is weaker than its name suggests,
that is said plainly here rather than left for a reader to discover.

## What the system is

A decision point between an agent runtime and the tools it wants to call. It
scores a proposed action with a model, applies deterministic policy, returns
`allow` / `deny` / `escalate`, and appends a hash-chained audit record.

## Tamper-evidence: what the hash chain does and does not prove

Each audit record stores `previous_hash` and `event_hash`, where the hash covers
the record's canonical JSON plus the previous hash. `GET /v1/audit/verify`
recomputes the whole chain.

**Detected:**

- Mutating any hashed field of a stored record. Verification reports
  `valid: false` and names the first invalid event ID. Confirmed by
  `TestIntegrationVerifyDetectsTamperedRow` and by manual `UPDATE` against a live
  database.
- Deleting a record from the middle of the chain (the link breaks).
- Re-labelling a v2 record as v1 to dodge the provenance fields —
  `chain_schema_version` is itself inside the v2 hash payload.

**Not detected — these are real limitations, not oversights:**

1. **An actor with full database write access can rewrite history.** Nothing
   about the chain is secret: an attacker who can `UPDATE` a row can recompute
   that record's hash and every subsequent hash, producing a chain that verifies
   cleanly. The chain proves *internal consistency*, not authenticity. Defeating
   this requires a secret or an external anchor the database cannot reach — a
   signed chain head, or periodic publication of the head hash to an
   append-only store outside the database's trust boundary. Neither is
   implemented.
2. **Tail truncation is undetectable.** Deleting the most recent N records leaves
   a shorter chain that is perfectly valid. `TestVerifyChainAcceptsTruncatedTail`
   documents this behaviour rather than pretending otherwise. `GET
   /v1/audit/chain/head` exists so an external observer can checkpoint the head
   position and hash; without something recording what the head *used to be*,
   truncation cannot be caught.
3. **The chain says nothing about whether a decision was correct** — only that
   the record has not changed since it was written.

## Pseudonymization: what it protects against

`agent_id`, `user_id`, and `resource` are stored as HMAC-SHA256 pseudonyms keyed
on `AGENTSHIELD_AUDIT_PSEUDONYM_SECRET`. This protects against an attacker who
reads the audit table but not the key.

**Limits:**

- It is deterministic by design, so equal inputs produce equal pseudonyms. That
  is what makes incident correlation possible, and it also means frequency
  analysis over a low-cardinality space (roles, common resource names) can still
  leak structure.
- Anyone holding the key can re-derive every pseudonym from a candidate list.
- `user_role`, `agent_role`, `tool`, `action`, and `resource_sensitivity` are
  stored **in the clear** — they are the fields the dashboard and policy review
  depend on.
- Rotating the secret breaks correlation across the rotation: the same user maps
  to different pseudonyms before and after. There is no re-keying path.
- The gateway starts in production only if the secret has been changed from its
  development placeholder; with the previous salted-SHA-256 construction and a
  publicly-known default, the pseudonyms would have been trivially reversible.

## Model risk

- **The model is a ranking signal, not an authority.** Its served, leakage-free
  configuration scores 0.7659 accuracy against a 0.7614 majority-class floor —
  it clears "always answer high risk" by 0.0045. Its ROC-AUC of 0.8275 is the
  real evidence it ranks risk sensibly. Policy, not the model, is what makes a
  decision defensible. See [`dataset_card.md`](dataset_card.md).
- **Out-of-distribution input is treated as untrustworthy.** Categorical values
  absent from the training vocabulary encode as all-zero, so the score reflects
  only the remaining inputs. The service reports `oov_ratio`, and above
  `AGENTSHIELD_MAX_OOV_RATIO` the gateway refuses to return `allow` and escalates
  instead. A model asked about a vocabulary it has never seen must not silently
  approve.
- **Held-out-group performance is worse than random-split performance**, and for
  held-out `agent_role` it falls *below* the majority-class floor. On an
  unfamiliar role the thresholded model is worse than a constant answer.
- **Stale or swapped artifacts are detectable, not prevented.** Every audit
  record carries `model_version` and `model_artifact_sha256`; the service refuses
  to serve if the artifact's recorded scikit-learn minor version differs from the
  runtime's, since cross-version unpickling is unsupported and could silently
  mis-score.
- The dataset's provenance is undocumented and its licence unknown. Treat all
  model numbers as characterising *this dataset*, not production traffic.

## Policy risk

A rule that references vocabulary the system never emits passes validation, reads
as protective, and never fires. Three of the six shipped rules were in exactly
that state — keyed on `tool: database_export`, `action: delete`, and
`agent_role: autonomous_admin`, none of which exist in the taxonomy the system
actually uses — which is why a 1,000-action run produced **zero denies** while
appearing to enforce a contractor-exfiltration ban.

`TestEveryShippedRuleIsReachable` now fails CI if any rule can no longer match a
realistic action, and `TestShippedPolicyProducesEveryDecision` asserts all three
decisions still occur. Policy vocabulary and model vocabulary remain legitimately
distinct namespaces — the gateway may front tools absent from training data — so
the guard asserts reachability, not equality.

Unrecognized `resource_sensitivity` ranks at the **maximum**, so a typo escalates
rather than silently downgrading.

## Not addressed in this repository

These are absent, not merely incomplete. Do not deploy against untrusted traffic
without them.

- **No authentication or authorization on any endpoint.** `/v1/authorize` and
  both audit endpoints are open. Anyone who can reach the gateway can read the
  audit log and mint decisions.
- **No rate limiting.** Full-chain verification is O(n) in time and memory
  (174 MB to verify 100K events), which makes it a denial-of-service surface.
- **No enforcement that tools are only reachable through the gateway.** A caller
  that bypasses it is unconstrained; AgentShield is advisory unless the
  surrounding infrastructure blocks the direct path.
- **No signed policy bundles, review history, or rollback.**
- **Replay protection is idempotency, not authentication.** A repeated
  `request_id` returns the original decision and writes no second audit event,
  and timestamps outside ±`AGENTSHIELD_MAX_CLOCK_SKEW` are rejected. Neither
  proves the caller is who it claims to be — request metadata is still trusted as
  presented.
- **No secret management.** Secrets arrive by environment variable.
