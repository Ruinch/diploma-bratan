# ModSec-WP source

Author: Eko Sakti Pramukantoro. Title: **WordPress Web Attack Audit Log Dataset (ModSec-WP)**. Zenodo release: 10 August 2026. [DOI 10.5281/zenodo.21872151](https://doi.org/10.5281/zenodo.21872151). Source license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Original workbook: `combined_final_dataset_augmented.xlsx`. Local name: `modsec_wp_v2.xlsx`. Download with `python practice/fetch_modsec_wp.py`; it verifies SHA256 before installing the file.

SHA256: `f959c79e185502b03206f6fdeb29306a65571394c2f009dda503d43ba306d16d`

MD5 published by Zenodo: `6d02547829e0b460ef6473d5603a84db`

The workbook is excluded from Git. The source page describes 108,883 transactions; this audit counts 108,883 **rule rows** and 27,686 distinct transaction IDs. The unit must be reconciled before model evaluation. Our preparation consolidates rule rows, retains 20 reviewed PHP-upload attempts as RCE, excludes five conflicting request keys, removes exact duplicates and holds out complete request families. These modifications and their hashes are recorded in `practice/modsec_wp_protocol.json`.

Source ModSecurity messages and response fields describe observations made after rule processing. They are retained locally for audit and are excluded from detector features.
