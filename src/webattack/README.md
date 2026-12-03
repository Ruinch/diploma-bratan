# Stable project interface

`workspace.py` manages experiment custody, pinned candidate manifests and
explicit offline research releases. `tools/manage.py` is the command-line entry.
This standard-library layer does not train or dynamically import model code.

The reviewed adapter delegates inference to the original frozen implementation.
Older module paths remain intact for source/hash/pickle compatibility. The
public method name is **Last-Layer Laplace Classifier**; internal archive IDs
are technical provenance, not a product version sequence.

To support another method, add a reviewed adapter with the same input/output
contract, actual prediction checks and a distinct model ID. Register its model
manifest, create a validated research release and activate it explicitly.
Never point an existing frozen path at different weights.

[Workflow and directory rules](../../experiments/WORKFLOW.md).
