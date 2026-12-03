# Source code

[webattack/](webattack/README.md) is the stable project interface for experiments,
candidate models and offline research releases. Use [tools/manage.py](../tools/manage.py).

The method name is **Last-Layer Laplace Classifier**. Its frozen scientific
implementation and imported predecessor modules keep their original paths and
hashes; serialized feature objects depend on some older import names. The
interface delegates to that implementation without changing predictions.

Future shared code belongs in `src/webattack/`; an independent method can use
a descriptive package in `src/`. Keep method names independent of run IDs.
New adapters require implementation and contract/behavior checks before release.
[Directory and workflow rules](../experiments/WORKFLOW.md).
