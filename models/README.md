# Model catalogue

[catalog.json](catalog.json) pins exact model manifests. The selected method is
**Last-Layer Laplace Classifier**; its [manifest](last-layer-laplace-20261110/model.json)
references existing frozen artifacts without copying or renaming weights.

Future candidates get their own physical `models/<model-id>/model.json`, based
on the [template](_template/model.json). Registration verifies artifacts and
the frozen experiment. It does not change the active research release.

The [offline release pointer](../apps/research_cli/active.json) is the explicit
selection for the stable CLI. Earlier encoders and feature objects retain their
original paths/imports. Model artifacts remain local, outside publication defaults.
[Experiment-to-release workflow](../experiments/WORKFLOW.md).
