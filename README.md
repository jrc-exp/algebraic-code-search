# Linear Code Records Over `GF(2)`–`GF(9)`

**Author:** Joseph Ryan Crawford, Independent Researcher (`joseph.r.crawford@gmail.com`)  
**Hardware:** one desktop workstation (AMD Ryzen 7 9800X3D + NVIDIA GeForce RTX 5070 Ti)  
**Release:** `v2.1.0` (December 8, 2026). It replaces `v2.0.x`; see [Releases](#releases).

---

## What this is

Generator matrices for **`1,252`** `(q, n, k)` cells where the stated minimum distance is above the lower bound in our December 2026 snapshot of [`codetables.de`](http://www.codetables.de/BKLC/index.html), over the seven fields that table covers.

| Evidence tier | Count | Fields | How the distance was checked | Folder |
| :--- | :---: | :--- | :--- | :--- |
| **Tier 1 — Magma** | **338** | all 7 | `MinimumWeight` and `NumberOfWords` in Magma V2.30-1, on the public online calculator. 332 are built from our own parent codes; 6 extend a matrix published by someone else and are credited as such. | [`submissions/tier1_magma_verified/`](submissions/tier1_magma_verified/README.md) |
| **Tier 2A — two of our programs** | **362** | `GF(8)`, `GF(9)` | Two separately written programs agree. In most cases both rest on the same theorem, so they guard against coding errors only. Not checked in Magma. | [`submissions/tier2_custom_verified/`](submissions/tier2_custom_verified/README.md) |
| **Tier 2B — one of our programs** | **552** | `GF(8)`, `GF(9)` | One GPU program. Not checked in Magma. | [`submissions/tier2_custom_verified/`](submissions/tier2_custom_verified/README.md) |
| **Total** | **1,252** | | | |

## What it is not

Please read these before citing a number from this repository.

1. **No new theorem and no construction claimed as new.** The searches apply constructions from the literature. The theorem that makes the Tier-2 distance proofs possible is Scott Duplichan's staircase theorem for cyclic codes (2026). Details and references are in [`docs/PRIOR_ART_AND_CREDITS.md`](docs/PRIOR_ART_AND_CREDITS.md).
2. **Only 338 of the 1,252 have been checked by an established tool.** The other 914 rest on programs written for this project that nobody outside it has reviewed. The online Magma calculator stops after 120 seconds and we have no Magma licence, which is why those 914 were not run through it. The one exception: three of the smallest Tier-2 codes over GF(8) finished on a second public calculator with a 300-second limit, and Magma returned the stated distance ([details](submissions/tier2_custom_verified/README.md#magma-scripts-for-a-licensed-installation)).
3. **Tier 2 rests on symmetric parent codes.** Our provers only handle codes with a rotation symmetry. Of the 914 Tier-2 records, 205 are such a code, 161 are a Construction X of two of them, 493 are one of these shortened, punctured or padded, and 55 follow from another record by a standard rule. Each record states which in its `basis` field, and [`verifiers/label_audit/check_basis.py`](verifiers/label_audit/check_basis.py) tests every stored matrix against that statement.
4. **A cell is not a new code.** `codetables.de` derives shortened and punctured neighbours from a parent by itself, so the number of separate new codes is well below 1,252. In Tier 2 it is at most the 366 parents.
5. **"Above the table" means above our snapshot.** The table changes. Four Tier-2 records are marked "NOT A FIRST" because Brouwer's 2007 table already listed their distance. We did not make that comparison for every cell.
6. **Tier-2 distances are lower bounds.** A codeword of weight exactly `d` is stored for 866 of the 914 Tier-2 records; for those, `d` is the exact minimum distance if the lower bound holds.
7. **Comparison with other 2026 work covers what we tracked.** We dropped `72` of our cells because one of the releases listed in [`docs/PRIOR_ART_AND_CREDITS.md`](docs/PRIOR_ART_AND_CREDITS.md) already had the same or a better distance. Other releases may exist that we did not see.
8. **Nothing here is peer reviewed.**

---

## Results by search family

The family names are working names for search programs, and the numbers match the `technique` field of the record files (there is no family 2). The breakdown and a short description of each are in [`TECHNIQUE_TO_RESULTS.md`](TECHNIQUE_TO_RESULTS.md).

| Search family | Fields | Tier 1 (Magma) | Tier 2 (2A / 2B) | Total | Code |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1a. Skew quasi-cyclic codes** (`F_q[x;theta]/(x^m-1)`) | `GF(8)`, `GF(9)` | **113** | **828** (`284` / `544`) | **941** | `engines/ore_skew/` |
| **1b. Skew negacyclic codes** (`F_q[x;theta]/(x^m+1)`) | `GF(9)` | **7** | **11** (`9` / `2`) | **18** | `engines/ore_skew/zen5_skew_hunter.rs`, `engines/ore_skew/ore_ideals/sqn9.py` |
| **3. Cyclic codes with Construction X/XX** | `GF(5)`, `GF(8)`, `GF(9)` | **1** | **73** (`69` / `4`) | **74** | `engines/lifting/gf8_campaign.py`, `verifiers/cyclic_bz/` |
| **4. "Quadratic sections", relative trace, projective geometry** | `GF(2)`–`GF(5)`, `GF(7)`, `GF(9)` | **88** | 0 | **88** | `engines/algebraic_geometry/quadratic_sections/` |
| **5. "Pauli–Gabor" (Heisenberg group orbit) codes** | `GF(8)` | **18** | 0 | **18** | `engines/algebraic_geometry/pauli_gabor/` |
| **6. Codes from planar functions** | `GF(3)` | **3** | 0 | **3** | `submissions/tier1_magma_verified/tier1_gf3.json` |
| **7. Group-algebra codes** | `GF(4)` | **7** | 0 | **7** | `engines/group_algebras/` |
| **8. Quasi-cyclic / quasi-twisted search with Construction X and column extension** | `GF(2)`–`GF(5)`, `GF(7)`, `GF(8)` | **95** | **2** (`0` / `2`) | **97** | `engines/crt_qt/`, `engines/lifting/` |
| **9. Extensions of matrices published by others (credited)** | `GF(3)`, `GF(4)` | **6** | 0 | **6** | `engines/lifting/chain_lift.py` (5 `GF(4)` from I. Bolívar Centeno; 1 `GF(3)` from a `codetables.de` construction) |
| **Total** | | **338** | **914** (`362` / `552`) | **1,252** | |

### By field

| Field | Tier 1 (Magma) | Tier 2A | Tier 2B | Total | Our cells dropped because another 2026 release has them |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GF(2)`** | **28** | 0 | 0 | **28** | 46 *(33 Li–Li–Sun, 13 Abirached)* |
| **`GF(3)`** | **91** | 0 | 0 | **91** | 0 |
| **`GF(4)`** | **65** | 0 | 0 | **65** | 11 *(Bolívar Centeno)* |
| **`GF(5)`** | **6** | 0 | 0 | **6** | 3 *(Patankar)* |
| **`GF(7)`** | **9** | 0 | 0 | **9** | 3 *(Cochinescu)* |
| **`GF(8)`** | **102** | 241 | 536 | **879** | 4 *(`nondoli11`)* |
| **`GF(9)`** | **37** | 121 | 16 | **174** | 5 *(`nondoli11`)* |
| **Total** | **338** | **362** | **552** | **1,252** | **72** |

---

## Checking the records yourself

```bash
# 1. File integrity and bookkeeping: checksums, matrix shapes, comparison with the
#    table snapshot and the registry of 2026 releases. It computes no minimum distance.
python verifiers/verify_submissions.py

# 2. Tier 1 in Magma (these are the runs we made on the online calculator):
magma submissions/tier1_magma_verified/magma_scripts/verify_tier1_gf8.m
cd submissions/tier1_magma_verified/magma_scripts && magma verify_all_tier1.m

# 3. Tier 2 in Magma, on a licensed installation: the 366 parent codes, smallest dimension first.
#    We have run only three of these blocks ourselves.
magma submissions/tier2_custom_verified/magma_scripts/verify_tier2_gf8_parents.m
magma submissions/tier2_custom_verified/magma_scripts/verify_tier2_gf9_parents.m

# 4. Every Tier-2 matrix against its own description (needs NumPy). Computes no distance.
python verifiers/label_audit/check_basis.py .

# 5. Re-run our CPU provers on the stored Tier-2 parent codes (build them first, see
#    verifiers/skew_provers/README.md). The small dimensions take seconds, the large ones hours.
python verifiers/recheck_parents.py . <folder_with_built_programs> out.json
```

---

## Repository layout

| Directory / file | Contents |
| :--- | :--- |
| [`submissions/tier1_magma_verified/`](submissions/tier1_magma_verified/README.md) | The `338` Magma-checked records, standalone `.m` scripts, and the record of the Magma results |
| [`submissions/tier2_custom_verified/`](submissions/tier2_custom_verified/README.md) | The `914` records checked only with our programs (`777` over `GF(8)`, `137` over `GF(9)`), a spot check of the provers on the stored matrices, and `.m` scripts for anyone with a Magma licence |
| [`submissions/zenodo/`](submissions/zenodo/) | Metadata and SHA-256 checksums for the Zenodo `v2.1.0` deposit ([10.5281/zenodo.24979638](https://doi.org/10.5281/zenodo.24979638)) |
| [`data/`](data/) | `codetables.de` snapshots, the registry of 2026 releases we compared against, and our record of Magma results |
| [`engines/`](engines/) | Search programs, by family |
| [`verifiers/`](verifiers/) | The integrity script, the Tier-2 distance provers (`skew_provers/`, `cyclic_bz/`, `parity_check_gpu/`), a script that re-runs them on the stored parents (`recheck_parents.py`), independent C checkers (`ansi_c/`), and the scripts that test records against their descriptions (`label_audit/`) |
| [`docs/`](docs/) | [`PRIOR_ART_AND_CREDITS.md`](docs/PRIOR_ART_AND_CREDITS.md): whose ideas this uses and what is ours. [`APPROACHES.md`](docs/APPROACHES.md): how the searches work and where they found nothing |
| [`TECHNIQUE_TO_RESULTS.md`](TECHNIQUE_TO_RESULTS.md) | Counts by search family |

---

## Releases

`v2.1.0` ([10.5281/zenodo.24979638](https://doi.org/10.5281/zenodo.24979638)) is the release to use. The earlier Zenodo deposit `v2.0.0` ([10.5281/zenodo.24972836](https://doi.org/10.5281/zenodo.24972836)) was made earlier the same day from an earlier state of the record files and descriptions and is superseded.

## Authorship, use of AI, licence

- **Author:** Joseph Ryan Crawford, Independent Researcher (`joseph.r.crawford@gmail.com`).
- **Zenodo:** [10.5281/zenodo.24979638](https://doi.org/10.5281/zenodo.24979638) (`v2.1.0`, latest; concept DOI [10.5281/zenodo.24865344](https://doi.org/10.5281/zenodo.24865344)), superseding [10.5281/zenodo.24972836](https://doi.org/10.5281/zenodo.24972836) (`v2.0.0`) and [10.5281/zenodo.24865345](https://doi.org/10.5281/zenodo.24865345) (`v1.0.0`).
- **Use of AI:** the search programs, the provers and most of the text in this repository were written by AI models (Google Gemini, Anthropic Claude, OpenAI Codex) working under the author's direction. The record files were audited with an AI model as well.
- **Licence:** MIT ([`LICENSE`](LICENSE)).
