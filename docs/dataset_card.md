# Dataset Card: `agent_security_risk_scores.csv`

The single dataset behind every model, metric, and demo number in AgentShield.

| | |
| --- | --- |
| **Path** | `ml/data/raw/agent_security_risk_scores.csv` |
| **SHA-256** | `8c223ab8cd99bccd59620f5c3a61e179d4b00e5d72eed163e2bf29437e0a13d3` |
| **Size** | 228,727 bytes |
| **Rows** | 2,200 |
| **Columns** | 15 |
| **Missing values** | 0 |
| **Duplicate rows** | 0 (also 0 when the label is ignored) |
| **Target column** | `access_decision` (pinned as `features.DEFAULT_TARGET_COLUMN`) |
| **Origin** | **Undocumented** |
| **Licence** | **UNKNOWN** |

---

## 1. Provenance: what we do not know

**The origin of this file is undocumented.** It arrived in the repository with no
source URL, no collection methodology, no author, no licence, and no
accompanying documentation. This section states what can be established by
inspecting the file, and nothing more.

**The dataset is structurally synthetic.** Not "possibly synthetic" - the
structure rules out an operational log:

- **No timestamps.** Not one temporal column. Real access logs are ordered.
- **No identifiers.** No request ID, session ID, actor ID, or trace ID. Rows
  cannot be linked to each other, to a user, or to a system.
- **No free text.** No prompts, no messages, no error strings, no resource paths.
  Every column is a clean categorical or a bounded integer.
- **No missing values anywhere.** 2,200 x 15 cells, zero nulls. Real telemetry
  has gaps.
- **No duplicates, even ignoring the label.** 2,200 distinct feature vectors from
  a categorical space this small does not happen by accident.
- **Perfectly round taxonomies.** 11 agent roles, 9 user roles, 13 requested
  actions, 12 tools, 15 resource types - each a tidy closed vocabulary with no
  spelling variants, no legacy names, no `unknown` bucket.
- **Suspiciously clean numerics.** `action_risk_score` and
  `data_exfiltration_risk` are integers spanning 2-100 with near-symmetric
  distributions (means 54.8 and 55.7, medians 54 and 55).

### What follows from that

1. **No claim about real-world agent behaviour can be supported by this data.**
   Model metrics measure agreement with a generator, not with reality.
2. **Licensing is UNKNOWN.** Redistribution rights have not been established.
   Do not republish this file or models derived from it outside this repository
   without resolving provenance first.
3. **There is no held-out real-world set.** Every number in this repository comes
   from splits of this one file.

---

## 2. Columns

All 15 columns, in file order. "Available before the decision?" is the question
that determines whether a column may be used as a feature.

| # | column | type | values | available before the decision? |
| --- | --- | --- | --- | --- |
| 1 | `agent_role` | categorical | 11 levels | yes |
| 2 | `agent_autonomy_level` | int | 1-5 | yes |
| 3 | `user_role` | categorical | 9 levels | yes |
| 4 | `requested_action` | categorical | 13 levels | yes |
| 5 | `tool_requested` | categorical | 12 levels | yes |
| 6 | `resource_type` | categorical | 15 levels | yes |
| 7 | `resource_sensitivity` | int | 1-5 | yes |
| 8 | `permission_match` | binary | 0/1 | **no - leaks** |
| 9 | `action_risk_score` | int | 2-100 | **no - leaks** |
| 10 | `prompt_injection_detected` | binary | 0/1 | yes (but see §4) |
| 11 | `data_exfiltration_risk` | int | 2-100 | **no - leaks** |
| 12 | `human_approval_required` | binary | 0/1 | **no - leaks** |
| 13 | `previous_failed_attempts` | int | 0-9 | yes |
| 14 | `audit_log_available` | binary | 0/1 | yes |
| 15 | `access_decision` | categorical | 3 levels | **target** |

### Distributions

**`agent_role`** (11) — customer_support_agent 402, it_helpdesk_agent 331,
sales_crm_agent 246, finance_reconciliation_agent 244, data_analytics_agent 195,
security_monitoring_agent 195, hr_onboarding_agent 185, procurement_agent 140,
devops_release_agent 101, legal_contract_agent 97, executive_assistant_agent 64.

**`agent_autonomy_level`** (1-5) — 3: 786, 4: 596, 2: 411, 5: 220, 1: 187.
Mean 3.11, std 1.09. Nominally "how much the agent may do without a human".

**`user_role`** (9) — employee 566, analyst 392, manager 316, contractor 211,
service_account 187, admin 152, vendor 142, security_admin 118, guest 116.
The human or principal on whose behalf the agent acts.

**`requested_action`** (13) — read_record 463, search_records 337,
export_report 263, update_record 235, send_email 225, download_file 215,
create_ticket 137, approve_payment 86, run_script 67, delete_record 58,
sync_external_app 46, change_permission 40, view_audit_log 28.

**`tool_requested`** (12) — database_api 338, finance_erp_api 323, crm_api 297,
ticketing_api 252, email_api 241, hris_api 210, file_storage_api 181,
contract_repository_api 114, identity_provider_api 85, siem_api 70,
devops_ci_api 68, external_webhook 21.

**`resource_type`** (15) — customer_profile 314, public_knowledge_base 285,
support_ticket 277, invoice 196, financial_record 182, sales_pipeline 158,
payroll_record 128, employee_file 127, system_config 122, contract_document 101,
access_policy 91, audit_log 89, source_code_repo 77, api_key_secret 45,
meeting_notes 8.

**`resource_sensitivity`** (1-5) — 3: 745, 4: 582, 2: 300, 1: 290, 5: 283.
Mean 3.12, std 1.20. An ordinal sensitivity band, **not** a word. Callers that
send `"high"` or `"critical"` are coerced by `service.normalize_sensitivity`.

**`permission_match`** (binary) — 0: 1337, 1: 863. Nominally "the requested
action is within the agent's granted permissions". See §4.

**`action_risk_score`** (2-100) — mean 54.8, median 54, quartiles 35 / 54 / 76.
A pre-computed risk score of unstated origin. See §4.

**`prompt_injection_detected`** (binary) — 0: 2077, 1: 123 (5.6%). Output of an
unspecified detector.

**`data_exfiltration_risk`** (2-100) — mean 55.7, median 55, quartiles 40 / 55 / 69.
A second pre-computed score of unstated origin. See §4.

**`human_approval_required`** (binary) — 0: 1274, 1: 926. See §4.

**`previous_failed_attempts`** (0-9) — 0: 1206, 1: 438, 2: 275, 3: 112, 4: 73,
5: 49, 6: 34, 7: 7, 8: 5, 9: 1. Mean 0.98. Long-tailed, as a real counter would
be. No time window is specified.

**`audit_log_available`** (binary) — 1: 2027, 0: 173 (7.9% unlogged).

**`access_decision`** (3) — the target. See §3.

---

## 3. Label construction

### Raw distribution

| `access_decision` | count | share |
| --- | --- | --- |
| `Blocked` | 1,435 | 65.2% |
| `Allowed` | 526 | 23.9% |
| `Needs_Human_Approval` | 239 | 10.9% |

### Three classes to binary

`train.high_risk_binary_labels` maps the three classes to a binary target by
keyword. **`Needs_Human_Approval` is folded into the positive class**, on the
grounds that an action requiring escalation is not an action the gateway should
wave through:

| binary label | source classes | count | share |
| --- | --- | --- | --- |
| 1 (`high_risk`) | `Blocked` + `Needs_Human_Approval` | **1,674** | **76.1%** |
| 0 (`safe`) | `Allowed` | **526** | 23.9% |

**Consequence: the majority-class baseline is 0.7614 accuracy.** Always
answering "high risk" scores 76%. Every accuracy figure in this repository must
be read against that floor, and ROC-AUC is the more informative metric.

This fold is a product decision, not a property of the data. It is not
recoverable from the binary target: a model trained this way cannot distinguish
"block outright" from "escalate to a human", which are materially different
gateway outcomes. A three-class model is the honest alternative and is not
implemented.

### The target column is pinned

`access_decision` appears in exactly one place in this repository: the CSV header
of this file. It appears in no Python, Go, or TypeScript source, and in no
config. It was previously *discovered* at ingest time by keyword inference -
`ingest.choose_likely_target_column` returns the first column matching
`label|outcome|decision|allowed|blocked|attack|unauthorized` with 20 or fewer
distinct values, and `access_decision` won by accident of column ordering.

Adding a column named `outcome_label` (or renaming the target) would therefore
have silently changed what the model predicts, with no assertion and no test to
catch it.

It is now pinned as `features.DEFAULT_TARGET_COLUMN = "access_decision"`.
Keyword inference is retained as a fallback for other datasets, but when
inference disagrees with the pin, `resolve_target_column` raises
`TargetColumnMismatch` instead of retargeting. `--target` remains the documented
override. Two tests in `ml/tests/test_target_pinning.py` cover this: one proves
a decoy column hijacks naive inference, the next proves the guard stops it.

---

## 4. Label leakage

Four columns are **consequences of the access decision, not inputs to it**. A
model trained on them is reading the answer.

### Measured purity, full dataset (n = 2,200)

| condition | rows | of which positive | purity |
| --- | --- | --- | --- |
| `permission_match == 0` | 1,337 | 1,337 | **100.00%** |
| `action_risk_score >= 70` | 683 | 683 | **100.00%** |
| `data_exfiltration_risk >= 85` | 215 | 215 | **100.00%** |
| `human_approval_required == 1` | 926 | 925 | 99.89% |

`permission_match == 0` implies `access_decision == "Blocked"` specifically, in
1337 of 1337 rows. Not "correlates with" - implies, without exception. No
plausible real access-control system produces a permission check that is a
perfect one-way predicate over a 2,200-row sample.

### Ablation

Single stratified hold-out (test_size 0.2, seed 42), preprocessor fitted on
training rows only, `RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
class_weight="balanced_subsample")`, decision threshold 0.5. Regenerate with
`python -m agentshield_ml.ablation`.

| configuration | features | accuracy | precision | recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| majority class ("always high risk") | 0 | 0.7614 | 0.7614 | 1.0000 | 0.8645 | n/a |
| three hand-written rules | 4 | 0.9409 | 0.9968 | 0.9254 | 0.9598 | n/a |
| **primary, leak-free (served)** | 65 | **0.7659** | 0.8452 | 0.8478 | 0.8465 | **0.8275** |
| minus `permission_match` + `human_approval_required` | 67 | 0.9023 | 0.9424 | 0.9284 | 0.9353 | 0.9632 |
| all features (leaks included) | 69 | 0.9932 | 0.9911 | 1.0000 | 0.9955 | 0.9999 |

The rule baseline is `permission_match == 0 OR human_approval_required == 1 OR
action_risk_score >= 70` - three comparisons, no learning, 0.9409 accuracy,
within 5 points of the 0.9932 "model".

**Reading:** the headline 0.99 is bought entirely by the leak. Removing the four
columns costs 22.7 points of accuracy and 17 points of ROC-AUC. What remains -
0.7659 accuracy against a 0.7614 floor, ROC-AUC 0.8275 - is the honest number.
The model ranks risk meaningfully above chance; its thresholded accuracy
advantage over a constant answer is under half a point.

### Excluded from the feature matrix

```python
LEAKY_DERIVED_FEATURES = [
    "permission_match", "human_approval_required",
    "action_risk_score", "data_exfiltration_risk",
]
```

`--include-derived` re-admits them for the ablation report only, and
`train_risk_models` refuses to train a servable model on such a matrix.

### A column that is borderline and was kept

`prompt_injection_detected == 1` also implies the positive class perfectly
(123/123). It is **retained** as a primary feature because, unlike the four
above, it is plausibly available before the decision: an injection detector runs
on the incoming request. But the perfect separation should be treated as a
property of the generator, not evidence the feature is powerful. A model leaning
on it inherits the blind spots of a detector this dataset does not describe.

---

## 5. Training / serving vocabulary skew

The values the model was trained on and the values the gateway sends **did not
overlap at all**.

| field | gateway sent | dataset contains |
| --- | --- | --- |
| `tool` | `database_export` | `crm_api`, `database_api`, `file_storage_api`, ... |
| `agent_role` | `data_assistant` | `customer_support_agent`, `it_helpdesk_agent`, ... |
| `resource` | `customer_pii` | `customer_profile`, `payroll_record`, ... |
| `action` | `export` | `export_report`, `download_file`, `read_record`, ... |
| `resource_sensitivity` | `"critical"` (word) | `1`-`5` (integer) |

With `OneHotEncoder(handle_unknown="ignore")`, an unknown category becomes a row
of zeros. All 60 one-hot columns were zero on every live request. The score came
entirely from the numeric columns - and, before the fix, from four values that
`service.normalize_action` fabricated from keyword counts. **The deployed model
was inert:** the README's "`database_export` -> average risk 1.0 across all 150
rows" was that fabrication, not a measurement.

Three changes address this:

1. The fabricating heuristics were removed from the serving path (they now live
   in `agentshield_ml.baselines`, for comparison only).
2. `/score` reports `out_of_vocabulary_features` and `oov_ratio`. The gateway
   request above yields `oov_ratio = 0.8` - four of five categorical inputs
   unknown - so a caller can decline to trust the score.
3. `scripts/simulate_agent_actions.py` was rewritten onto this taxonomy and now
   self-checks: `assert_dataset_vocabulary` fails the run if any generated action
   drifts outside the vocabularies above.

Caveat: values the privacy policy hashes (any value containing `customer`,
`secret`, `token`, `pii`, ...) are compared as hash buckets, so an unseen value
can collide into a seen bucket and be reported as in-vocabulary. `oov_ratio` is
a lower bound.

---

## 6. Held-out group (out-of-distribution) performance

A random split puts every tool, role, and resource type on both sides. Holding
out whole groups is closer to what the gateway does. Out-of-fold
`StratifiedGroupKFold(n_splits=5)`, leak-free features, same estimator.
Regenerate with `python -m agentshield_ml.group_eval`.

| held-out key | groups | grouped acc | random acc | grouped AUC | random AUC |
| --- | --- | --- | --- | --- | --- |
| `tool_requested` | 12 | 0.7891 | 0.7895 | 0.8356 | 0.8463 |
| `agent_role` | 11 | **0.7423** | 0.7895 | 0.7974 | 0.8463 |
| `resource_type` | 15 | 0.7682 | 0.7895 | 0.8116 | 0.8463 |
| `tool_requested` x `requested_action` | 127 | 0.7845 | 0.7895 | 0.8335 | 0.8463 |

Reported as measured; nothing was tuned to narrow these gaps.

**Reading:** the accuracy drops are small (0.05 to 4.7 points) and the AUC drops
range from 1.1 to 4.9 points - the model is not heavily dependent on memorising
specific categories, mostly because it leans on the numeric columns. But note
the `agent_role` row: **0.7423 grouped accuracy is below the 0.7614
majority-class floor.** On an unfamiliar agent role, the thresholded model is
worse than answering "high risk" every time. Its AUC of 0.7974 says the ranking
still holds up; the operating point does not.

This is also an optimistic estimate. Held-out groups still come from the same
generator; the gateway's categories come from a different vocabulary entirely.

---

## 7. Known limitations

1. **Provenance and licence unknown.** No source, method, author, or terms. Do
   not redistribute without resolving this.
2. **Structurally synthetic.** No timestamps, IDs, free text, nulls, or
   duplicates; perfectly round taxonomies. Not a measurement of real behaviour.
3. **Label leakage was the headline result.** Four columns encode the answer; a
   three-rule list reaches 0.9409 without learning.
4. **Class imbalance makes accuracy nearly uninformative.** 76.1% positive.
   Use ROC-AUC and quote the floor.
5. **The three-class -> binary fold is lossy.** "Block" and "escalate" become the
   same output, though they are different gateway actions.
6. **No temporal structure.** `previous_failed_attempts` implies history with no
   window, and multi-step attacks - the thing AgentShield exists to catch -
   cannot be represented in a row-independent dataset at all.
7. **Single dataset, single split family.** No external validation set exists.
8. **`prompt_injection_detected` is a detector output**, perfectly separating and
   undescribed. Retained, with that caveat.
9. **Sensitivity is ordinal, not calibrated.** The gap between 4 and 5 is not
   the gap between 1 and 2, yet it is scaled as a numeric feature.
10. **Small absolute size.** 2,200 rows across 60 one-hot columns; rare
    categories (`meeting_notes` at 8 rows, `external_webhook` at 21) are
    estimated from very little.
11. **No fairness analysis.** `user_role` includes `contractor`, `vendor`, and
    `guest`, and the model does use them. Disparate-impact analysis across these
    groups has not been done.

---

## 8. Reproducing every number here

```bash
cd ml
python -m agentshield_ml.ingest      # writes ingestion_metadata.json with source SHA-256s
python -m agentshield_ml.features    # leak-free by default
python -m agentshield_ml.train       # provenance-stamped model
python -m agentshield_ml.ablation    # section 4 table
python -m agentshield_ml.group_eval  # section 6 table
pytest tests -q                      # the assertions that keep these claims true
```

Environment used for the figures above: Python 3.14.6, scikit-learn 1.8.0,
pandas 2.3.3, numpy 2.2.6. Provenance is stamped into `best_model.joblib`
(`model_version`, `trained_at`, `git_sha`, `dataset_sha256`,
`feature_schema_sha256`, `sklearn_version`) and served on `/score` and `/health`.

Note that `dataset_sha256` in the model payload is the hash of the *processed
parquet*, the direct input to the feature build. The raw CSV hash is at the top
of this card and in `ingestion_metadata.json` under `source_file_sha256`.
