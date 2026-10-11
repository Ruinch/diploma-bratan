# Frozen model artifact

`modsec_wp_models.joblib` is the original fitted v1 bundle (10,069,966 bytes), copied without refitting. SHA256:

`73008376a92d45fe0e65d18aa8b4db91eddb2706e398f148abc95f938fc05ca9`

Training environment and all model choices are recorded in `../modsec_wp_model_lock.json`. The observation prototype verifies the artifact hash **before** loading it. Only load the trusted repository artifact: joblib deserialization can execute code.

The bundle contains the shared fitted text transforms, deterministic heads and diagonal-Laplace parameters. It contains no request table. It was trained on the ModSec-WP dataset by Eko Sakti Pramukantoro, [Zenodo DOI 10.5281/zenodo.21872151](https://doi.org/10.5281/zenodo.21872151), licensed CC BY 4.0. The preparation reconciled labels and removed duplicates; full provenance is in the frozen protocol.

This artifact is supplied for research reproduction and observation. The reported family-shift error rates fail the proposed deployment criteria.
