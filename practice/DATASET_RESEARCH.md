# Dataset selection for the thesis (audit: 2026-10-11)

## Recommended primary dataset: ModSec-WP v2

Source: E. S. Pramukantoro, *WordPress Web Attack Audit Log Dataset (ModSec-WP)*, Zenodo, version 2, 2026-08-10. DOI: https://doi.org/10.5281/zenodo.21872151. Download: https://zenodo.org/records/21872151/files/combined_final_dataset_augmented.xlsx?download=1. The Zenodo API reports CC BY 4.0 (`https://zenodo.org/api/records/21872151`). Cite the author and DOI when using it. The audit log was collected from the authors' controlled WordPress research installation; it is not a sample of unrestricted internet-wide production traffic.

The local copy is `practice/data/modsec_wp_v2.xlsx`. The downloaded file was checked against the repository's MD5 `6d02547829e0b460ef6473d5603a84db`. It contains **108,883 rows and 26 columns**. Available request fields include method, URL, request line, user agent, and body. Response fields and ModSecurity rule metadata are also present. The six labels are `normal` 12,597; `sqli` 69,631; `xss` 8,625; `bruteforce` 7,568; `fileinclusion-ldf` 6,290; and `rce` 4,172.

### Direct file audit

- `request_body` is empty in 99,849 rows; `response_body` is empty in 81,818 rows. A URL and method text model is still viable, but body-based claims must be qualified.
- There are 572 completely identical rows.
- Only **18,474 unique combinations of `request_line` and `request_body`** remain. Keeping the first row of each combination gives `sqli` 12,692; `bruteforce` 1,886; `xss` 1,270; `normal` 1,168; `fileinclusion-ldf` 902; `rce` 556. These counts depend on row order: all 25 conflicting combinations first appear as `normal`.
- **25 request-line/body combinations have conflicting class labels.** Twenty are single PHP-upload transactions represented by one `normal` rule row and three `rce` rows; classify these as RCE *attempts* after transaction-level review. The other five have conflicting labels across transactions and should be excluded from request-only classification. The reproducible preparation in `practice/prepare_modsec_wp.py` therefore yields **18,469 unique requests**: `sqli` 12,692; `bruteforce` 1,886; `xss` 1,270; `normal` 1,143; `fileinclusion-ldf` 902; `rce` 576. It does not establish whether attacks succeeded.
- A coarse family key (method, path, query-parameter names, body structure) is highly concentrated: one family contains 95.96% of SQLi, 95.75% of XSS, and 93.74% of brute-force examples. Brute force has only two such families. A family-disjoint three-way split with all classes represented in train, validation and test is impossible at this granularity. The preparation script creates a two-way family holdout with all six classes represented, holding out the smaller attack families as an intentionally different-family challenge. The source hash, preparation code hash, split files, allowed model fields, and final-test policy are frozen in `practice/modsec_wp_protocol.json`. Tune within training and keep the final test labels untouched. Do not interpret the holdout as a representative random sample.
- Response status is strongly tied to some labels (for example, most XSS rows have status 500). For a request-time detector, `response_*`, ModSecurity `message_*`, `action*`, transaction IDs, timestamp, and client address must be excluded from input. Keep them only for auditing and grouping.
- The source description itself warns about near-duplicate automated requests and recommends deduplication or group-aware splitting.

## Independent benchmark: ATRDF dataset 3

Source: S. Lavian and Ariel Cyber Innovation Center, *The API Traffic Research Dataset Framework (ATRDF)*, Cisco–Ariel University API Security Detection Challenge, 2023: https://github.com/ArielCyber/Cisco_Ariel_Uni_API_security_challenge . Dataset archive: https://github.com/ArielCyber/Cisco_Ariel_Uni_API_security_challenge/blob/main/Datasets/dataset_3_train.7z . The repository does not declare a licence in its GitHub metadata; check permission before redistributing raw files.

The downloaded 42.2 MiB archive contains a 242 MB JSON array with **144,500 request/response records**. Request schema: `headers`, `method`, `url`, `body`, and, only for attacks, `Attack_Tag`. Label distribution: Benign 128,384; XSS 3,335; Cookie Injection 3,250; SQL Injection 3,181; Log Forging 1,627; RCE 1,593; LOG4J 1,568; Directory Traversal 1,562. There are 14,826 duplicate request objects, counted with `Attack_Tag` included. An independent paper has evaluated ATRDF: https://arxiv.org/html/2405.11247 .

`Attack_Tag` is the target, not a model feature. Use only information available at request arrival; do not include response data. ATRDF is a separate API environment and should not be mixed blindly with WordPress data. It is useful as an external-domain test on overlapping labels (`Benign/normal`, `SQL Injection/sqli`, `XSS/xss`, `RCE/rce`; directory traversal requires more careful mapping to WordPress's broader file-inclusion class).

## Suggested experimental protocol

1. Freeze source URLs, file hashes, audit script, and class map before modeling.
2. Define a request-time input from method, URL and body; evaluate the user-agent field separately. No label, response, rule, time or identity metadata may enter model features.
3. Resolve conflicting request labels and audit duplicate or near-duplicate request groups. Freeze a grouping rule before tuning and verify class support in every planned partition. If a family-disjoint split lacks adequate class coverage, report that limitation and use a separate external-domain or held-out-family evaluation rather than silently relaxing the rule. Report raw and unique class supports separately.
4. Reserve a final test set and tune on train/validation only. Compare a strong TF-IDF + linear baseline against a deterministic compact model and uncertainty-aware methods (for example, Bayesian/MC-dropout/Laplace), all using the same representation and split.
5. Report macro-F1, per-class precision/recall, confusion matrix, calibration (ECE and Brier score), negative log-likelihood, risk–coverage curves, and error-detection AUROC. Include uncertainty under a held-out attack class and on ATRDF overlapping classes, with confidence intervals.
6. Describe both datasets honestly: ModSec-WP is a controlled, instrumented WordPress testbed and ATRDF is an API challenge corpus. Neither alone proves performance on live production traffic or unknown zero-day attacks.

The existing `HttpParamsDataset` experiment in this repository is a payload-value pilot and should be kept as preliminary work, not treated as the final request-level evaluation.
