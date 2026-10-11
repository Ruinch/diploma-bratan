# Experiments and reproduction

The completed experiment is **ModSec-WP**, followed by an external **ATRDF dataset 3** test. HttpParamsDataset is an earlier pilot. The observation prototype and historical v2 audit are under `practice/shadow/` and `practice/v2/`.

## Completed five-class source-label experiment

[exploratory/README.md](exploratory/README.md) records a completed matched comparison on 25,425 unique requests: boosted trees, compact MAP and its full-covariance Laplace Bayesian version, each with seeds 17/42/73. Only method, URL and body enter the shared fit-only TF-IDF/SVD/L2 representation. All three artifacts are saved in `artifacts/source_exploratory_seed*.joblib`; seed 17 was prespecified for demonstration. Reports, calibration/risk plots, external probes, provenance hashes and the local HTTP/audit benchmark are included.

This is retrospective evidence with publisher/oracle labels, **zero independent project human reviews**, and no new sealed final test. Bayesian holdout macro-F1 is 0.796–0.825, four-app stress macro-F1 0.337–0.371. Bayesian MI ranks errors worse than maximum probability on the identical Bayesian predictions. Local p95 is 12.11 ms versus MAP 11.46 ms, measured with reporting work also running on the host. It cannot unlock blocking or replace the prospective data gate below.

```powershell
.venv/Scripts/python.exe -m practice.exploratory.verify_release
```

## Prospective experiment aligned with the thesis topic

The future independently reviewed primary labels are exactly `normal`, `sqli`, `xss`, `command_injection`, `path_traversal`. Generic RCE and File Inclusion are not aliases. Its preparation snapshot concerns the prospective human-reviewed experiment; the completed source-label comparison above is separate.

- [sources/README.md](sources/README.md): verified original SR-BH2020 (2020; 287,386 source-label candidates after exact duplicate/conflict filtering; no XSS tag) and seven WAF Comparison Project browser-visit collections (2024; 7,322 unique inputs). Source labels remain provisional. Seven visit collections are not seven independent data generators.
- [lab/README.md](lab/README.md): actual fresh collection on 2026-10-11 from DVWA, PyGoat, Juice Shop and DVGA. 123 requests / 120 unique inputs; generator intent gives normal 84, SQLi 17, XSS 6, command injection 9, traversal 4. Responses and oracle evidence remain private and separate. These are small development seeds, not deployment traffic or sealed final data.
- [review/README.md](review/README.md): a local blind UI; round 1 contains 284 unique requests (84 WCP + 80 SR-BH2020 + 120 lab). Only one person is currently available; no human reviews have been completed at preparation time. No AI, oracle, generator or duplicate identity is counted as another independent reviewer.
- [research/README.md](research/README.md): a full covariance Laplace posterior with explicit consistent likelihood/prior, matched MAP baseline and strong simple baseline on the exact same TF-IDF/SVD matrix. MI and maximum probability are compared on identical Bayesian predictions. Separate selection/calibration groups and a fresh held-out final application are required. The guarded runner refuses the current not-ready release template.

Preparing data does not extend a sample's reviews to unreviewed records. More independent XSS/traversal workflows, legitimate actions on the same endpoints and a second independent reviewer remain necessary. Published 2020/2024 corpora are new to this project, not temporally fresh. Do not pool normal-only and attack-only sources into an apparent strong benchmark without controlling source-label confounding. Existing v1 results and locks below are unchanged.

## Environment and preserved evidence

The completed models were trained with **Python 3.13.15**, NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1. Use that Python version and install `practice/requirements.lock.txt` for the recorded environment, including plotting and archive readers. The older `requirements.txt` is part of the frozen protocol and is preserved byte-for-byte; it pins the original experiment dependencies but omits the later plotting/archive tools.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r practice/requirements.lock.txt
.venv\Scripts\python practice/verify_release.py
.venv\Scripts\python practice/shadow/cli.py replay practice/shadow/example_requests.jsonl
```

`practice/reports/` holds exact copies of final result/audit files and `practice/artifacts/` contains the frozen model. The prototype works from these tracked paths when ignored `derived/` files are absent. `verify_release.py` checks their hashes and provenance without loading the model or accessing raw test labels. Start with the prototype, not a new fit or final evaluation.

ModSec-WP is [Eko Sakti Pramukantoro's CC BY 4.0 release](https://doi.org/10.5281/zenodo.21872151); download the pinned workbook with `python practice/fetch_modsec_wp.py`. The original and large derived data remain outside Git. See `practice/data/MODSEC_WP_SOURCE.md` for attribution and the transaction/row distinction.

## HttpParamsDataset pilot

This is an offline classifier for HTTP parameter values. It is not a deployed web application firewall.

1. Use the recorded Python 3.13.15 environment above.
2. Install the exact versions in requirements.lock.txt.
3. Run python practice/experiment.py from the repository root.
4. Compare the new practice/results.json with the supplied result file.

The dataset snapshot, source commit, hash, and MIT licence are under practice/data/. The experiment uses fixed random seeds. Model-only timing depends on the processor, threading configuration, and library build; the classification results should be much more stable. The timing excludes text feature extraction and request handling.

The principal observed result on the source-matched test split is macro-F1 0.9878 for full-feature TF-IDF logistic regression and 0.8144 for the compact diagonal-Laplace head. The nine-example held-out command-injection probe is too small to support a zero-day claim. All limitations are discussed in the thesis.

## ModSec-WP preparation

Run `python practice/audit_modsec_wp.py` to reproduce the source-label audit. Run `python practice/prepare_modsec_wp.py` to consolidate rule rows by transaction, retain 20 reviewed PHP-upload attempts as `rce`, and exclude five request keys with conflicting labels across transactions. The derived directory is ignored by Git. The script writes a combined audit table, split index, labeled training data, final test inputs without labels, final test labels in a separate file, and a preparation report. Model inputs are exactly `method`, `url`, and `body`. The request ID, label, family ID, and split are identifiers, targets, or evaluation metadata, not features.

The frozen protocol is `practice/modsec_wp_protocol.json`; run `python practice/freeze_modsec_wp.py` to verify its source, code, and output hashes before training. Train only from `practice/derived/modsec_wp_train.jsonl`. Keep `practice/derived/modsec_wp_final_test_labels.jsonl` closed until preprocessing, model, hyperparameters, calibration, and thresholds are selected from training data. The combined audit table contains test labels and must not be used for training or tuning.

The train/test split holds out complete coarse request families. Train counts are `normal` 1,029, `sqli` 12,179, `xss` 1,216, `bruteforce` 1,768, `fileinclusion-ldf` 773, and `rce` 306. Test counts are 114, 513, 54, 118, 129, and 270 respectively. The test is an intentionally different-family challenge, not a representative random sample. There is no family-disjoint validation partition because brute force has only two coarse families. The existing payload experiment above uses a different dataset and does not consume these prepared files.

## ModSec-WP model comparison

`python practice/train_modsec_wp.py fit` trains the three fixed models from the labeled training file and saves `practice/modsec_wp_model_lock.json`. It uses a training-only 80/10/10 fit/calibration/validation split. `python practice/train_modsec_wp.py evaluate` reads the final test labels only after fixing all predictions and refuses a second evaluation. Results are in `practice/derived/modsec_wp_final_results.json`; per-request probabilities are in `practice/derived/modsec_wp_final_predictions.jsonl`. `python practice/analyze_modsec_wp_results.py` reproduces paired uncertainty intervals in `practice/derived/modsec_wp_pairwise_comparison.json` without changing any model. All models read the same method, URL, and body text. The compact deterministic and diagonal-Laplace models share exactly the same 64-dimensional TF-IDF/SVD representation and MAP weights; the Laplace model averages 64 weight samples around those weights.

| Model | Final macro-F1 | Final accuracy | Raw Brier | Calibrated Brier | Calibrated entropy error AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF logistic | 0.3759 | 0.3907 | 1.0370 | 1.1763 | 0.5070 |
| Compact deterministic | 0.3899 | 0.4399 | 1.0294 | 1.0497 | 0.3048 |
| Compact diagonal Laplace | 0.3903 | 0.4424 | 1.0246 | 1.0508 | 0.3026 |

The calibration temperatures were fitted only within training. Their final-test Brier scores are worse than the raw scores, showing that this calibration did not transfer across request families. The Laplace model's error-detection AUROC from mutual information is 0.2715. A paired 1,000-resample bootstrap puts the calibrated macro-F1 difference (Laplace minus deterministic) between -0.0009 and 0.0017, and the calibrated entropy error-AUROC difference between -0.0085 and 0.0035. The raw Brier difference is -0.0048 (95% percentile interval -0.0073 to -0.0023), a small probability-score improvement that does not survive the frozen temperature calibration. Compact deterministic exceeds TF-IDF logistic by 0.0140 macro-F1 (paired 95% interval 0.0035 to 0.0241).

The internal random validation macro-F1 was about 0.998 for all three models, versus 0.376-0.390 on the family-held-out test. All three models have zero test recall for `bruteforce` and `fileinclusion-ldf`. This is a serious cross-family generalization failure, and these results do not support a claim that Bayesian uncertainty reliably detects unfamiliar attacks. Do not retune on the final test; any new method requires a new, explicitly versioned evaluation.

## ModSec-WP confidence and human referral

Run `python practice/check_modsec_wp_uncertainty.py` to reproduce the post-hoc audit in `practice/derived/modsec_wp_uncertainty_audit.json`. It verifies all frozen hashes, reproduces the saved predictions, and uses the original training-only validation fold to set referral cutoffs. The cutoff accepts the least uncertain 80% of that validation fold. The final test is used only for measurement. The full report contains ten equal-width reliability bins for raw and temperature-scaled probabilities, error-detection AUROC, risk-coverage summaries, and paired bootstrap intervals.

| Model | Raw ECE (10 bins) | Calibrated ECE | Raw Brier | Calibrated Brier |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF logistic | 0.4814 | 0.5874 | 1.0370 | 1.1763 |
| Compact deterministic | 0.4773 | 0.5002 | 1.0294 | 1.0497 |
| Compact diagonal Laplace | 0.4690 | 0.4976 | 1.0246 | 1.0508 |

The Laplace model is wrong on 668 of 1,198 test requests (55.76%), including 469 of 742 requests assigned at least 99% class probability. Training-only temperature calibration worsens both final-test ECE and Brier for every model.

For the *same Laplace predictions*, `1 - maximum class probability` has error-detection AUROC 0.3122, while Laplace predictive mutual information has 0.2715. Both are below 0.5: higher uncertainty tends to rank correct predictions above errors. The paired 1,000-resample interval for mutual information minus maximum-probability AUROC is [-0.0556, -0.0266]. At an 80% test coverage used **only descriptively**, accepted error rates are 57.66% for maximum probability and 65.59% for mutual information; the paired interval for the latter minus the former is [6.15, 9.49] percentage points.

With cutoffs fixed on training validation, maximum probability automatically accepts 600 test requests and gets 409 wrong (68.17% error). Mutual information accepts 665 and gets 431 wrong (64.81% error). The accepted subsets are less accurate than the unfiltered test set; referral by either score does not make automated decisions safer in this shift. All 118 brute-force errors and 118 file-inclusion errors remain in the automatically accepted subset under both Laplace referral rules. Human-review accuracy is not estimated. The training-only validation fold was a random within-training split, so its thresholds are especially vulnerable to the observed request-family shift.

## ATRDF external transfer and withheld attack

The external source is [ATRDF dataset 3](https://github.com/ArielCyber/Cisco_Ariel_Uni_API_security_challenge/blob/main/Datasets/dataset_3_train.7z). Choices were recorded in `practice/atrdf_transfer_protocol.json` before inference. Install the locked environment, then run `python practice/fetch_atrdf.py` to obtain and verify the source. `python practice/evaluate_atrdf_transfer.py` is the historical inference command; it writes `practice/derived/atrdf_transfer_results.json`. The completed result is already tracked under `practice/reports/`. Raw archives and extracted requests remain ignored because ATRDF's redistribution terms were not established. No ATRDF rows were used for training or calibration.

Only `method`, `url`, and `body` are model inputs. The ATRDF absolute URL is converted to a path plus query, matching the ModSec-WP input convention. The test maps `Benign→normal`, `SQL Injection→sqli`, `XSS→xss`, and `RCE→rce`; predictions of the other two ModSec-WP classes count as errors. Requests with conflicting labels at the same visible input are removed, then exact visible-input duplicates are collapsed. Of 144,500 raw ATRDF records, 201 visible-input keys conflict (all between benign and LOG4J); 72,749 unique requests remain in the four mapped classes. Their support is 70,632 normal, 2,110 SQLi, three XSS, and four RCE. No selected input is an exact match to ModSec-WP training. The official file is called `train` for the ATRDF challenge, but it is used solely as external test data here.

| Frozen model | Unique-input accuracy | Four-class macro-F1 | SQLi recall | XSS recall | RCE recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF logistic | 97.61% | 0.4654 | 17.82% | 2/3 | 0/4 |
| Compact deterministic | 97.72% | 0.4856 | 24.31% | 2/3 | 0/4 |
| Compact diagonal Laplace | 97.70% | 0.4851 | 24.31% | 2/3 | 0/4 |

Always predicting normal would achieve 97.09% accuracy on this unique-input set. The reported attack metrics have limited diversity: SQLi covers two method/path/query-name templates, XSS has three unique inputs, and RCE four. Two RCE-labelled inputs contain encoded `<script>` text; one XSS-labelled input has no script text in the allowed fields. The source labels are retained, but these cases constrain the interpretation. The report also includes record-weighted results to show the effect of duplicates; those scores are secondary.

`Log Forging` was fixed as the withheld attack because it is absent from ModSec-WP training and its attack text is visible in the URL. Its 1,626 unique requests all belong to one method/path/query-name template. The Laplace classifier predicted `normal` for all 1,626, with at least 90% class probability for 1,583. As an uncertainty ranking task, `1 − max class probability` separated this attack from the mapped ATRDF requests with AUROC 0.9520; Laplace mutual information achieved 0.9223. At thresholds fixed on ModSec-WP training validation, the two scores referred 1,626/1,626 and 1,621/1,626 withheld requests respectively, while referring 38.20% and 24.59% of mapped requests. These observations concern this one ATRDF template and do not establish detection of arbitrary unseen attacks.
