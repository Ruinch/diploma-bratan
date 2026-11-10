# V33 repository cleanup and GitHub preparation

The author requested removal of material unrelated to V33, including redundant
PDF/Word/presentation documents, and preparation of a GitHub publication tree.
No Git command, upload, commit, push or remote change was performed.

## Result

**Deleted 4,438 files from 254 exact paths: 5,214,682,022 logical bytes
(5.21 GB).** These are actual deletions, not moves to another archive directory.
Old independent model branches, generated numeric exports, obsolete inventories,
coursework, article/presentation drafts and unrelated helpers were removed.

[Exact plan with original hashes](DELETE_PLAN.json), [independent preflight](DELETE_PREFLIGHT.json)
and [actual deletion receipt](DELETION_RESULT.json) preserve the operation record.
The native PowerShell executor checked absolute workspace containment, every
planned file hash, absence of junctions/nested Git metadata and protected-file
intersections before its first deletion. Old manifests/seals were not rewritten.

## Retained scientific and original material

- Complete V33 scientific package, six model packages and executed predecessor
  dependencies, including feature classes and the five V17 prefix caches.
- Canonical English LaTeX, full thesis edition E, final PDF/Overleaf archive,
  bibliography and visual/build evidence. Their bytes are unchanged.
- V34–V37 scientific evidence supporting the thesis appendix. These related
  negative results do not become selected alternative thesis models.
- Original sources, author decisions, private/closed labels, journals and
  databases. Mixed historical roots containing original inputs remain local.
- Compatible historical paths and junctions; private data custody is separate
  from publication permission.

[Dependency review](DEPENDENCIES.md), [exact original/privacy exceptions](DEPENDENCIES_PRIVACY.json)
and [protected bytes before](PROTECTED_BEFORE.json) document these boundaries.
The historical Russian manuscript remains an author source; old exported
editions were removed. No thesis text or scientific parameter was edited.

## Prepared public repository

[Open the prepared folder](public_repository/README.md). It contains the
English thesis, complete Overleaf sources, bibliography, aggregate V33 results,
figures, original method source and compatible source dependencies. Its README
describes the runnable mathematical example and local pipeline prerequisites.

Raw datasets, closed/private labels, author journals, databases, row-level
predictions, environments, trained model binaries and large caches are excluded.
The public copy supports reading/compiling the manuscript and inspecting/testing
the mathematical source. Full HTTP inference and corpus replay use the retained
permitted local inputs and pinned environment.

```powershell
.venv/Scripts/python.exe -X utf8 -B tools/prepare_github_v33.py check --json
```

The publication checker verifies the explicit file set, SHA-256 bindings,
archive members, reparse points, file sizes and high-confidence credential
patterns. Root ignore rules also restrict newly added files. The existing Git
index/history has not been inspected: ignore rules do not remove already
tracked history. The prepared folder contains no inherited Git metadata.

No project-wide licence was invented or assigned. Third-party source rights
remain attached to the local data; those datasets are not redistributed.

## Verification

[Final checks](FINAL_CHECK.json), [protected bytes after](PROTECTED_AFTER.json),
[V33 behavior comparison](PREDICTION_COMPARISON.json) and [navigation links](LINKS.json)
record the executed checks. The complete V33/E hash check and the local
prediction across all six encoders are repeated after deletion. Comparison
uses the same artificial GET /health input; no HTTP request, training or new
accuracy evaluation is performed.

Historical `project.py`/layout checks are also recorded with their real exit
codes. Their October snapshots can name intentionally removed artifacts and
earlier thesis hashes; these are not silently repaired. LaTeX and PDF were
unchanged, so this cleanup does not claim a fresh compilation or visual review.
