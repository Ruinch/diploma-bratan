# Local V33 model artifacts

The thesis uses [last_layer_laplace_v33_20261110](last_layer_laplace_v33_20261110/README.md).
The primary representation is `hidden_dropout_seed17`; ordinary MAP and
Laplace MC64 share a refined parameter point. All six V33 packages remain
because the original readiness checks cover them together.

V24 feature references, V26 encoders and V31 selection records are retained
where the executed dependency chain requires them. V17 remains a source of
compatible feature/cache state. V34–V37 packages support appendix evidence.
Other independent model branches were removed.

These artifacts remain local and are excluded from the public GitHub copy.
Legacy `current`/`legacy` aliases retain their historical meaning; they do not
select V33. [Dependencies and cleanup](../audits/v33_github_cleanup_20261110/README.md).
