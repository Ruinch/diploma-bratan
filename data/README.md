# Local data custody and V33 examples

[Artificial V33 input](examples/v33/README.md) is the only request example
selected for the public research supplement. It is not training or test data.

Raw sources, release manifests, author decisions, closed labels and local
sessions are preserved locally. Candidates and synthetic intent labels remain
distinct from accepted training releases and observed exploitation labels.
This cleanup does not relabel data or use a closed set for model tuning.

`raw`, `processed` and `author_labels` are compatibility junctions. Do not
traverse them recursively or assume that their targets may be published.
The public GitHub copy excludes this data history, row-level predictions,
private journals, SQLite/HAR captures and cache arrays.

[V33 protocol and role definitions](../experiments/last_layer_laplace_v33_20261110/README.md)
· [publication scope](../audits/v33_github_cleanup_20261110/README.md).
