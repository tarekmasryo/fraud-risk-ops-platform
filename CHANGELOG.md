# Changelog

## Unreleased — scikit-learn security and reference model migration

- Restore shipped FP/FN costs (1/10), select min-cost thresholds only on the original calibration split without refitting models, and retain public policy metadata.
- Align Streamlit Local/API effective thresholds and add real-model policy compatibility regression coverage.
- Pin pyarrow to 25.0.1 so the Streamlit console opens again: newer releases refuse the pinned NumPy 1.26.4. The tests missed it because MLflow 3.17.2 kept pyarrow below 26 in the development environment, so CI now also opens the console in its runtime image.
- Update MLflow to 3.18.0 for GHSA-wqmh-qccw-pqwf and GHSA-28fh-3wp4-rx6v.
- Accept CVE-2026-137940 in Pillow 13.0.0 until 2027-01-31, because no patched release exists yet. The affected `ImageMath` code is not used here.
- Show the stored holdout results on Model Metrics, and the importances learned in training on Model Insights, when the loaded data has no fraud labels. The built-in sample no longer carries labels: its random rows made both models score 0.000.
- Plot the KPI trends against the threshold instead of reporting their value at threshold 1.0, which was always zero for precision and recall.
- Keep chart titles clear of legends and axis labels, and replace the README screenshots, four of which showed a different page.

- Upgrade scikit-learn to 1.5.2 and regenerate the coherent reference model release from independently verified Kaggle dataset version 3.
- Remove the CVE-2024-5206 exception after a no-exemption installed-environment audit.
- Preserve API schemas and model keys; probabilities, min-cost thresholds, and the policy version intentionally change.
- Record provenance, split fingerprints, calibration/holdout metrics and new golden witnesses; historical performance parity is not claimed.
- See [migration evidence](docs/SKLEARN_MIGRATION.md) for limitations and pending CI/browser gates.

## v0.1.0 — Final release hardening

- Reworked `scripts/train.py` to use separate train, calibration/threshold-selection, and holdout-test reporting splits.
- Marked packaged artifact metrics as reference-only and moved operational metric claims to regenerated artifacts.
- Added configurable CORS allowlisting and prod-mode guards for auth and wildcard CORS.
- Replaced byte-by-byte Redis response parsing with buffered RESP reads.
- Added offset pagination for audit-log reads.
- Made the SQLite store singleton thread-safe.
- Documented policy/artifact cache restart behavior and queue/audit trade-offs.

## v0.1.0 — Release closure fixes

- Routed API and worker scoring through shared application services.
- Added Streamlit API-mode batch chunking based on backend limits.
- Forwarded selected policy presets or manual thresholds from the UI to the API.
- Added expected SHA-256 artifact checksum validation in the readiness contract.
- Expanded Grafana panels for HTTP latency, prediction errors, policy usage, and batch-job status.
- Added regression tests for metadata limits, UI/API chunking, policy forwarding, and checksum-manifest validation.

## v0.1.0 — Final public reference hardening

- Added persisted `/v1/metrics/summary` for reviewer/dashboard operational state.
- Protected `/metadata` when auth mode is enabled.
- Seeded model-version and threshold-policy reference tables from shipped artifacts.
- Moved request/response contracts into `api/schemas.py` for a cleaner API boundary.
- Enabled JSON logs for API and worker services in Docker Compose.
- Added README screenshots using existing `assets/` images.
- Removed the unused PowerShell environment stub.

## v0.1.0

- Added Dependabot configuration matching the documented dependency-update policy.
- Added protected-mode auth forwarding from the Streamlit console to the FastAPI backend.
- Refactored environment settings to resolve values at `Settings()` creation time instead of import time.
- Tightened JWT header validation for the local protected-mode token flow.
- Updated README, API, operations, and security docs to match the implemented auth/dependency behavior.
- Repositioned the project as a production-style ML risk operations reference.
- Added explicit risk decision fields to scoring responses.
- Added fail-closed artifact readiness behavior by default.
- Added policy/version metadata alignment across public artifacts.
- Strengthened audit persistence with policy version, decision, reason hints, and input hashes.
- Tightened policy resolution so invalid explicit policies fail with `400` instead of silently falling back.
- Reported request latency in single-record prediction responses.
- Protected versioned policy/model metadata routes when auth is enabled.
- Rewrote README and architecture docs with confident release-scope wording tied to the implemented system.
- Added engineering notes covering clean-code boundaries and design-pattern choices.
- Removed local runtime/cache files from the distributable release package.
