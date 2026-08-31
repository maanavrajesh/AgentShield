# AgentShield ML

Risk-scoring model and FastAPI service for AgentShield.

`pyproject.toml` declares `readme = "README.md"`, so this file is also what makes
`pip install ./ml` build its metadata successfully.

---

## Headline: what this model is and is not

The shipped dataset contains four columns that are **consequences of the access
decision rather than inputs to it**. Training on them produces a model that
looks near-perfect and predicts nothing:

| configuration | accuracy | ROC-AUC | servable? |
| --- | --- | --- | --- |
| majority class ("always high risk") | 0.7614 | n/a | - |
| three hand-written rules over the derived columns | 0.9409 | n/a | no |
| **primary, leak-free (what we serve)** | **0.7659** | **0.8275** | yes |
| all features, leaks included | 0.9932 | 0.9999 | no |

Read the leak-free row against the **majority-class row**, not against the leaky
one. Its accuracy advantage over answering "high risk" every time is about half
a point. Its ROC-AUC of ~0.83 is the real evidence that it ranks risk sensibly;
accuracy on a 76%-positive dataset is close to uninformative.

Regenerate this table with `python -m agentshield_ml.ablation`.

## Pipeline

```bash
pip install -e ./ml                 # or: pip install "./ml[dev,explain]"
cd ml
python -m agentshield_ml.ingest     # raw CSV  -> processed parquet + report
python -m agentshield_ml.features   # parquet  -> feature matrix, labels, groups, preprocessor
python -m agentshield_ml.train      # features -> best_model.joblib + metrics
python -m agentshield_ml.ablation   # leakage ablation report (JSON + markdown)
python -m agentshield_ml.group_eval # held-out-group / OOD report (JSON + markdown)
pytest tests -q
```

Artifacts land in `ml/data/processed/`:

```
processed/
  agent_actions.parquet          ingested, column-normalised dataset
  ingestion_metadata.json        row/column counts, dtypes, source SHA-256s
  features/
    feature_matrix.parquet       encoded features (one row per action)
    labels.parquet               the raw target column
    groups.parquet               raw categoricals kept for group splitting
    feature_names.json           ordered feature schema
    preprocessing_pipeline.joblib
    feature_metadata.json        column policy, vocabulary sizes, exclusions
  models/
    best_model.joblib            model + provenance block
    metrics.json                 per-split metrics, threshold selection audit
    feature_importance.csv
    confusion_matrix.csv
    ablation_report.{json,md}
    group_evaluation.{json,md}
```

## Modules

| module | role |
| --- | --- |
| `ingest` | CSV discovery, column normalisation, schema report, source hashes |
| `features` | privacy-aware preprocessing, leakage exclusion, group frame, vocabulary |
| `train` | model selection, threshold selection, provenance, grouped splitting |
| `ablation` | the leakage evidence table |
| `group_eval` | held-out-group (OOD) evaluation |
| `baselines` | the rule baseline and the retired serving heuristics - not on the serving path |
| `service` | FastAPI `/score` and `/health` |
| `schemas` | request/response models |
| `provenance` | hashes, timestamps, git SHA, model version |

## The four decisions worth knowing about

### 1. Leaky columns are excluded by default

```python
LEAKY_DERIVED_FEATURES = [
    "permission_match", "human_approval_required",
    "action_risk_score", "data_exfiltration_risk",
]
```

`permission_match == 0` implies `access_decision == "Blocked"` in 1337/1337 rows.
`action_risk_score >= 70` implies the positive class in 683/683 rows. These are
excluded from the feature matrix. `--include-derived` re-admits them **for the
ablation report only**; `train_risk_models` refuses to train a servable model on
a matrix built with that flag.

### 2. The target column is pinned

`access_decision` appears nowhere in this repository except the CSV header - it
was previously discovered by keyword inference at ingest time, so adding a column
named `outcome_label` (or renaming the target) would silently change what the
model predicts. `DEFAULT_TARGET_COLUMN` pins it. Inference remains the fallback
for other datasets, but when inference disagrees with the pin,
`resolve_target_column` raises `TargetColumnMismatch` rather than retargeting.
`--target` is the documented override.

### 3. The service reports what it has never seen

`OneHotEncoder(handle_unknown="ignore")` encodes an unknown category as a row of
zeros, which downstream is indistinguishable from a confident score. The fitted
vocabulary is persisted on the preprocessor, and every `/score` response carries:

- `out_of_vocabulary_features` - e.g. `["tool_requested=database_export", ...]`
- `oov_ratio` - fraction of categorical inputs the model has never seen

A gateway-style request (`tool=database_export`, `agent_role=data_assistant`,
`resource=customer_pii`, `action=export`) scores `oov_ratio == 0.8`: four of five
categorical inputs are unknown, so the score reflects the numeric inputs alone.
**A high `oov_ratio` means the score should not be trusted for that action.**

One caveat: values the privacy policy routes through hash bucketing are compared
as buckets, so an unseen value can collide into a seen bucket. Those entries
render as `column=<hashed:hash_NNN>`. The OOV signal is a lower bound.

### 4. Explanations say which method produced them

`attribution_method` is either:

- `treeshap` - real per-row attributions, when the optional `shap` extra is
  installed (`pip install "./ml[explain]"`).
- `global_importance_x_active_value` - the fallback. A ranking of globally
  important features that happen to be active on this row. It is an association,
  not a per-action attribution, and the reason strings say so.

`shap` ships compiled extensions and does not build on every Python version;
**it is not installed on Python 3.14 in this environment**, so the fallback is
what runs today. Both paths are covered by the tests.

The response field is `active_globally_important_features`. `top_features` is
kept as a byte-identical alias for the gateway's existing decoder.

## `/score` contract

```jsonc
{
  "risk_score": 0.948755,
  "predicted_label": "high_risk",
  "decision_threshold": 0.415,
  "model_name": "random_forest_classifier",
  "model_version": "0.2.0+f3579a155fc9",
  "model_artifact_sha256": "2d99497c...",
  "oov_ratio": 0.8,
  "out_of_vocabulary_features": ["agent_role=data_assistant", "tool_requested=database_export"],
  "attribution_method": "global_importance_x_active_value",
  "active_globally_important_features": [{"feature": "num__resource_sensitivity", "value": 1.57, "importance": 0.135}],
  "top_features": [/* alias of the above */],
  "reasons": ["4 of 5 categorical inputs are outside the model's training vocabulary ..."]
}
```

`GET /health` returns the same provenance plus `status`, `model_loaded`,
`missing_artifacts`, and `load_error`. When artifacts are missing, `/score`
returns **503** with the health payload as the error detail.

Environment overrides: `AGENTSHIELD_MODEL_PATH`,
`AGENTSHIELD_PREPROCESSOR_PATH`, `AGENTSHIELD_FEATURE_IMPORTANCE_PATH`.

## Provenance

Every `best_model.joblib` carries `model_version`, `trained_at` (UTC ISO 8601),
`git_sha`, `dataset_sha256`, `feature_schema_sha256`, and `sklearn_version`. The
service SHA-256s the artifact file at load and publishes it on both endpoints, so
a score can be traced to an exact file, dataset, and commit.

`model_version` is `<schema version>+<first 12 hex of the feature-schema hash>`,
which makes it deterministic: the same data and code produce the same version,
and a changed feature schema changes it automatically.

### scikit-learn version is enforced, not just recorded

Estimators are unpickled at service start. **scikit-learn does not support
unpickling across a minor version**: it emits `InconsistentVersionWarning` and
the reconstructed object may be subtly wrong rather than failing outright - a
mis-loaded tree ensemble keeps returning risk scores, just wrong ones.

`scikit-learn` is therefore pinned to `>=1.8,<1.9` rather than an open floor.
An open `>=1.4` let a fresh `pip install -e ml[dev]` resolve a newer minor than
the artifacts were trained with. `joblib`, `numpy`, and `pandas` carry
major-version bounds for the same reason (joblib serialises the artifact, numpy
arrays live inside it).

Belt and braces: the service compares the artifact's recorded `sklearn_version`
against the running one at load and classifies the result on `/health` as
`sklearn_version_status`:

| status | meaning | serves? |
| --- | --- | --- |
| `match` | identical versions | yes |
| `patch_mismatch` | same minor, different patch - pickle layout is unchanged | yes |
| `incompatible` | **different major/minor** | **no - `/score` returns 503** |
| `unknown` | artifact predates provenance capture | yes |

`/health` also reports `runtime_sklearn_version` and a
`sklearn_version_message` naming both versions and the fix. To raise the pin,
bump the range in `pyproject.toml` **and retrain** in the same change.

## Known limitations

- **The dataset is undocumented and structurally synthetic.** See
  `docs/dataset_card.md`. Nothing here should be read as a measurement of real
  agent behaviour.
- **Accuracy is a weak metric here.** The positive class is 76% of rows. Use
  ROC-AUC and the majority-class floor.
- **`prompt_injection_detected` is also perfectly separating** (123/123 positive)
  but is retained as a primary feature: unlike the excluded four it is plausibly
  an input available before the decision. It is a detector output, so a model
  leaning on it inherits that detector's blind spots.
- **Held-out-group performance is worse than the random split**, most for
  `agent_role`. See `models/group_evaluation.md`. Nothing was tuned to close it.
- **Training and serving vocabularies do not match** unless callers use the
  dataset taxonomy. `scripts/simulate_agent_actions.py` has been aligned and
  self-checks; other callers have not.
- **Threshold selection was changed** from precision-first to F1-maximising.
  With the leak-free feature set the old objective selected 0.848, yielding 39%
  recall and 53% accuracy - worse than a constant answer. `metrics.json` records
  the operating point under both objectives.
- **Artifacts are tied to a scikit-learn minor version.** Raising the pin
  requires retraining; the service refuses to serve stale artifacts rather than
  loading them across a minor boundary. In the Docker image the model arrives on
  a read-only mount, so a host/image version drift shows up as a degraded
  `/health` rather than as wrong scores.
