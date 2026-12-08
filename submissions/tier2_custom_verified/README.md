# Tier 2 Archive: 914 Linear Codes Checked Only With Our Own Programs (`GF(8)` & `GF(9)`)

**Author:** Joseph Ryan Crawford (Independent Researcher, `joseph.r.crawford@gmail.com`)  
**Date:** 2026-12-08

**Read this first.**

- Three of the 914 records have been run through Magma's `MinimumWeight` (see [Magma scripts](#magma-scripts-for-a-licensed-installation)); the other 911 have not. These records are kept apart from [`../tier1_magma_verified/`](../tier1_magma_verified/README.md) (`338` codes that have) for that reason.
- The distances here are lower bounds, `d >=` the stated value, from programs written for this project. Those programs have not been reviewed by anyone outside it.
- Every record states how its matrix is built (`basis`), and [`check_basis.py`](../../verifiers/label_audit/check_basis.py) tests all 914 stored matrices against that. That check is about the matrices, not about the bounds.

---

## Why these codes were not checked in Magma

The Magma runs behind Tier 1 used the public University of Sydney **Magma V2.30-1** online calculator, which stops a job after **120 seconds** of CPU time. We do not have a Magma licence.

| Field | Where the online calculator finished `MinimumWeight` on our codes | Tier-2 `k` range | Codewords up to scalars, `(q^k - 1)/(q - 1)` |
| :--- | :--- | :---: | :--- |
| **`GF(8)`** | `k <= 11` (all `n <= 128`), `k = 12` (`n <= 119`), and some short `k = 13..14` | **`k = 13..59`** (`777` codes) | `7.85e10` (`k=13`) up to `2.7e52` (`k=59`) |
| **`GF(9)`** | `k <= 9` (all `n <= 128`), some short `k = 10..11` and `k = 17..18` | **`k = 12..32`** (`137` codes) | `3.53e10` (`k=12`) up to `4.2e29` (`k=32`) |

No `(q, n, k)` cell is in both tiers. Every code that finished inside the 120-second limit is in Tier 1.

---

## How the distances were checked

The provers work only on codes with a cyclic-type symmetry: cyclic, skew-cyclic and skew quasi-cyclic codes. They rest on the **staircase theorem**: a word of weight at most `F` in such a code has a rotation in which every prefix of length `L` holds at most `floor(F*L/n)` nonzero symbols. This theorem is Scott Duplichan's (binary cyclic codes, 2026); see [`docs/PRIOR_ART_AND_CREDITS.md`](../../docs/PRIOR_ART_AND_CREDITS.md). Our programs apply it over `GF(8)` and `GF(9)` and to skew-cyclic codes, where the rotation is followed by the Frobenius map and still moves supports by one place.

Records that are not themselves symmetric are tied to symmetric codes by a standard rule, stated in the record's `provenance` text and, in a form a program can test, in its `basis` field:

| `basis` | `GF(8)` | `GF(9)` | Total | The stated `d` follows from |
| :--- | :---: | :---: | :---: | :--- |
| `symmetric` | 153 | 52 | **205** | a prover run on this code |
| `construction_x` | 139 | 22 | **161** | prover runs on two symmetric codes and the distance of a short tail code |
| `derived` | 437 | 56 | **493** | a record of the same file (three times: of Tier 1), shortened, punctured or padded |
| `edge` | 48 | 7 | **55** | another record of the same file, as a subcode, shortening, puncturing or extension |

| Sub-tier | `GF(8)` | `GF(9)` | Total | What it means |
| :--- | :---: | :---: | :---: | :--- |
| **Tier 2A — two programs** | **241** | **121** | **362** | Two separately written programs gave the same answer for the parent code. For most records they are a C++ and a Rust staircase program from [`verifiers/skew_provers/`](../../verifiers/skew_provers/README.md), or one of those and the GPU version. They share no code, but **they rest on the same staircase theorem**, so they guard against a programming error, not against an error in the shared argument. The exceptions use a second argument: the `GF(8)` cyclic Construction X/XX records (`verifiers/cyclic_bz/verify_gf8_cyclic.cpp` enumerates on an information set with the classical one-window bound) and three small records checked by parity-check columns (`verifiers/parity_check_gpu/`). |
| **Tier 2B — one program** | **536** | **16** | **552** | One program, in nearly all cases `verifiers/skew_provers/skew_gpu_prover*.rs`, a GPU version of the same staircase search. The campaign notes say it was compared with Magma V2.30-1 on smaller codes that Magma could finish, with no disagreement; those test runs are not in this repository. Each record here has a single run of a single program behind it. |
| **Total** | **777** | **137** | **914** | Full `k x n` generator matrices are in `tier2_gf8_777.json` and `tier2_gf9_137.json`. |

Where our working files name the programs that were run on a record's parent code, the record carries them in `checked_by` (817 of 914 records). A record has the sub-tier of the parent its chain of derivations ends at.

### Spot check on the stored matrices

The proof runs behind these records were made during the search and take about 13 hours of logged machine time in total; they were not all repeated on the files as published. On December 8, 2026 we re-ran the two CPU programs on the stored matrices of the smallest parents with [`verifiers/recheck_parents.py`](../../verifiers/recheck_parents.py): 46 parents were tried with a limit of 60 seconds per run, 41 finished and had their bound confirmed by both programs (about 2.5e11 words tested), and 5 did not finish in the limit. The runs are listed in [`spot_check_2026-12-08.json`](spot_check_2026-12-08.json). A Lee–Brickell search on all 914 stored matrices found no codeword lighter than the stated `d`, which proves nothing but would have caught a wrong matrix with a much smaller distance.

### What a record does and does not contain

- `d` is a lower bound. `distance_exact` is `true` exactly on the 866 records that store a codeword of weight `d` in `attaining_word`; for the other 48 the files support `d >=` the value and nothing more.
- `A_d` is empty on every Tier-2 record.
- Four records say **"NOT A FIRST"** in their `provenance` (`[74,43,18]_8`, `[75,44,18]_8`, `[76,45,18]_8`, `[77,46,18]_8`): Brouwer's table of 2007 listed that distance and the current `codetables.de` table does not. They are explicit codes for a value that was once listed. They are counted in the 914.
- A table such as `codetables.de` derives shortened and punctured neighbours from a parent by itself, so the number of separate new codes is at most the 366 parents, not 914.
- `source_file` names the file of our working tree the record came from. Those files are not in this repository.

## Field Representations

- **`GF(8)`:** `ext<GF(2) | x^3 + x + 1>`, digit `0..7` = `c0 + 2*c1 + 4*c2` for `c0 + c1*w + c2*w^2`.
- **`GF(9)`:** `ext<GF(3) | x^2 + 2*x + 2>` (`t^2 = t + 1`), digit `0..8` = `c0 + 3*c1` for `c0 + c1*t`.

## Magma scripts for a licensed installation

`magma_scripts/` holds standalone scripts with the same encoding and field polynomials as Tier 1.

| Script | Records | Order |
| :--- | :--- | :--- |
| `verify_tier2_gf8_parents.m` | the `292` parent codes over `GF(8)` | dimension, then length |
| `verify_tier2_gf9_parents.m` | the `74` parent codes over `GF(9)` | dimension, then length |
| `verify_tier2_gf8.m` | all `777` codes over `GF(8)`, `k = 13..59` | as in the record file |
| `verify_tier2_gf9.m` | all `137` codes over `GF(9)`, `k = 12..32` | as in the record file |

**Start with the parents scripts.** A parent is a record whose stated distance rests directly on a run of our programs (`basis` is `symmetric` or `construction_x`). The other `548` records follow from a parent, or in three cases from a Tier-1 record, by shortening, puncturing, padding or taking a subcode, so they need no run of their own. Each block prints its running time, the script stops at the first failed assertion, and any block can be run alone after the lines that define the field.

```bash
magma magma_scripts/verify_tier2_gf8_parents.m
magma magma_scripts/verify_tier2_gf9_parents.m
```

We have no licence, so we have not run these scripts as a whole, and the larger dimensions may be out of reach for Magma as well.

**What we did run (December 8, 2026).** A second public calculator, `calculator.magma-maths.org`, allows 300 seconds per job. On it the three parents of dimension 13 over `GF(8)` finished, and Magma V2.30-1 returned the stated distance each time:

| Code | Magma `MinimumWeight` | Seconds |
| :--- | :---: | :---: |
| `[99, 13, 65]_8` | `65` | `167.9` |
| `[101, 13, 66]_8` | `66` | `144.9` |
| `[108, 13, 72]_8` | `72` | `205.2` |

The smallest `GF(9)` parent, `[100, 12, 68]_9`, did not finish in 300 seconds. No other Tier-2 record was tried. The three records carry a `magma_run` entry and the details are in [`magma_runs_2026-12-08.json`](magma_runs_2026-12-08.json). `NumberOfWords` was not run for them, so they are still listed here and not in Tier 1.
