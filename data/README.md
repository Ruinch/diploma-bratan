# Local data custody and request examples

[Artificial HTTP input](examples/http/README.md) is the stable CLI example.
It is not training or test data. The historical publication snapshot keeps
its original copy of the same inert request.

Raw sources, release manifests, author decisions, closed labels and local
sessions are preserved locally. Candidates and synthetic intent labels remain
distinct from accepted training releases and observed exploitation labels.
This cleanup does not relabel data or use a closed set for model tuning.

`raw`, `processed` and `author_labels` are compatibility junctions. Do not
traverse them recursively or assume that their targets may be published.
The public GitHub copy excludes this data history, row-level predictions,
private journals, SQLite/HAR captures and cache arrays.

[Saved protocol and role definitions](../experiments/shared-map-laplace-20261110/README.md)
· [new data/source destinations](../experiments/WORKFLOW.md)
· [publication scope](../audits/v33_github_cleanup_20261110/README.md).
