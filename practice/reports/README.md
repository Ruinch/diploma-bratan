# Frozen evidence snapshots

These JSON files are exact copies of the completed v1 outputs under the ignored `practice/derived/` directory. They are tracked so the thesis, prototype and release checks work in a fresh checkout without downloading request corpora or re-opening a final evaluation.

- `modsec_wp_preparation.json`: source audit, reconciled labels, deduplication and family split.
- `modsec_wp_final_results.json`: original once-opened final evaluation.
- `modsec_wp_pairwise_comparison.json`: paired post-hoc bootstrap comparison.
- `modsec_wp_uncertainty_audit.json`: calibration, confidence errors, risk coverage and frozen validation cutoffs.
- `atrdf_transfer_results.json`: external mapped-class and withheld-attack results without retraining.

`practice/release_evidence.json` pins the complete report hashes. `practice/verify_release.py` checks these bytes and report provenance against the protocol/model locks and the figure data. Deployment gate calculations also reject changed reports before using their confusion matrices. Bootstrap intervals are observation-based; repeated generator templates limit their interpretation. Human-review accuracy was not measured. Neither a high probability nor referral counts as successful protection by itself.
