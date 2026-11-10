# V33 source code

The selected method is [research_laplace_v33_20261110](research_laplace_v33_20261110/README.md).
Its objective, shared MAP, Hessian, covariance and Gaussian sampling are unchanged.

The predecessor chain V24 → V26 → V28 → V29 → V31 supplies fixed encoders,
transforms and protocol checks. Earlier feature classes, especially V12/V13,
retain their module names because serialized objects import them.
`research/` also retains historical pickle compatibility.

V34–V37 source supports the thesis appendix. Unrelated implementations were
removed. Original source bytes bound by the retained scientific packages were
preserved; [exact dependency scope](../audits/v33_github_cleanup_20261110/DEPENDENCIES.md).

[Local commands](../tools/README.md) · [public research source](../audits/v33_github_cleanup_20261110/public_repository/README.md).
