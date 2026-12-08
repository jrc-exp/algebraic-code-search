# Tier 2 Archive: 914 Linear Codes Checked Only With Our Own Programs (`GF(8)` & `GF(9)`)

**Author:** Joseph Ryan Crawford (Independent Researcher, `joseph.r.crawford@gmail.com`)  
**Date:** 2026-12-08

**Read this first.**

- Nothing in this folder has been run through Magma's `MinimumWeight`. These records are kept apart from [`../tier1_magma_verified/`](../tier1_magma_verified/README.md) (`338` codes that have) for that reason.
- The distances here are lower bounds, `d >=` the stated value, from programs written for this project. Those programs have not been reviewed by anyone outside it.
- An audit on 2026-12-08 found that for **103 of the 914 records the stored matrix is not the code the record describes**. See [`LABEL_AUDIT.md`](LABEL_AUDIT.md). Four stored matrices are unverified; replacement matrices for those four cells are in [`label_audit.json`](label_audit.json).

---

## Why these codes were not checked in Magma

All Magma runs in this project used the public University of Sydney **Magma V2.30-1** online calculator, which stops a job after **120 seconds** of CPU time. We do not have a Magma licence.

| Field | Where the online calculator finished `MinimumWeight` on our codes | Tier-2 `k` range | Codewords up to scalars, `(q^k - 1)/(q - 1)` |
| :--- | :--- | :---: | :--- |
| **`GF(8)`** | `k <= 11` (all `n <= 128`), `k = 12` (`n <= 119`), and some short `k = 13..14` | **`k = 13..59`** (`777` codes) | `7.85e10` (`k=13`) up to `2.7e52` (`k=59`) |
| **`GF(9)`** | `k <= 9` (all `n <= 128`), some short `k = 10..11` and `k = 17..18` | **`k = 12..32`** (`137` codes) | `3.53e10` (`k=12`) up to `4.2e29` (`k=32`) |

No `(q, n, k)` cell is in both tiers. Every code that finished inside the 120-second limit is in Tier 1.

---

## How the distances were checked

The provers work only on codes with a cyclic-type symmetry: cyclic, skew-cyclic and skew quasi-cyclic codes. They rest on the **staircase theorem**: a word of weight at most `F` in such a code has a rotation in which every prefix of length `L` holds at most `floor(F*L/n)` nonzero symbols. This theorem is Scott Duplichan's (binary cyclic codes, 2026); see [`docs/PRIOR_ART_AND_CREDITS.md`](../../docs/PRIOR_ART_AND_CREDITS.md). Our programs apply it over `GF(8)` and `GF(9)` and to skew-cyclic codes, where the rotation is followed by the Frobenius map and still moves supports by one place.

Records that are not themselves symmetric are tied to a symmetric parent by a standard rule (shortening, puncturing, appended columns, Construction X) stated in the record's `provenance` text.

| Sub-tier | `GF(8)` | `GF(9)` | Total | What it means |
| :--- | :---: | :---: | :---: | :--- |
| **Tier 2A — two programs** | **241** | **121** | **362** | Two separately written programs gave the same answer for the labelled code. For the skew-cyclic and skew quasi-cyclic records the two programs are `verifiers/skew_provers/stair*.cpp` and `skew_verify*.rs`. They share no code, but **both rest on the same staircase theorem**, one walking the coordinates from the left and the other from the right. They guard against a programming error, not against an error in the shared argument. The same holds for the `GF(9)` cyclic Construction X/XX records (`verifiers/cyclic_bz/fable_cyclic_check_gf9.cpp` and `fable_cyclic_check_gf9_b.cpp`: two enumerations, one theorem). Only for the `GF(8)` cyclic Construction X/XX records do the two programs use different arguments: `verify_gf8_cyclic.cpp` enumerates on an information set with the classical one-window bound, and `fable_cyclic_check2.cpp` uses the staircase. |
| **Tier 2B — one program** | **536** | **16** | **552** | One program, `verifiers/skew_provers/skew_gpu_prover*.rs`, a GPU version of the same staircase search. The campaign notes say it was compared with Magma V2.30-1 on smaller codes that Magma could finish, with no disagreement; those test runs are not in this repository. Each record here has a single run of a single program behind it. |
| **Total** | **777** | **137** | **914** | Full `k x n` generator matrices are in `tier2_gf8_777.json` and `tier2_gf9_137.json`. |

The sub-tier describes the proof of the code the record names. For the 103 records in the label audit, the stored matrix is a different code, and 37 of those carry the Tier 2A flag.

### What a record does and does not contain

- `d` is a lower bound. `distance_exact` is `true` on 856 records, but a codeword of weight exactly `d` is stored for only 358; for the others the files support `d >=` the value and nothing more.
- `A_d` is empty on every Tier-2 record.
- Four records say **"NOT A FIRST"** in their `provenance` (`[74,43,18]_8`, `[75,44,18]_8`, `[76,45,18]_8`, `[77,46,18]_8`): Brouwer's table of 2007 listed that distance and the current `codetables.de` table does not. They are explicit codes for a value that was once listed. They are counted in the 914.
- 322 records are a parent code itself, 493 are a parent shortened, punctured or padded, and 99 are described in other ways (mostly the cyclic Construction X/XX campaign). A table such as `codetables.de` derives shortened and punctured neighbours from a parent by itself, so the number of separate new codes is well below 914.

## Field Representations

- **`GF(8)`:** `ext<GF(2) | x^3 + x + 1>`, digit `0..7` = `c0 + 2*c1 + 4*c2` for `c0 + c1*w + c2*w^2`.
- **`GF(9)`:** `ext<GF(3) | x^2 + 2*x + 2>` (`t^2 = t + 1`), digit `0..8` = `c0 + 3*c1` for `c0 + c1*t`.

## Magma scripts for a licensed installation

`magma_scripts/` holds standalone scripts with the same encoding and field polynomials as Tier 1, sorted by `(k, n)` so the smallest cases run first:

- `magma_scripts/verify_tier2_gf8.m` (`777` codes, `GF(8)`, `k = 13..59`)
- `magma_scripts/verify_tier2_gf9.m` (`137` codes, `GF(9)`, `k = 12..32`)

```bash
magma magma_scripts/verify_tier2_gf9.m
magma magma_scripts/verify_tier2_gf8.m
```

We have no licence, so we have not run these scripts, and the larger dimensions may be out of reach for Magma as well. A Magma run on the stored matrices is the check that would settle the label audit, and any record it confirms belongs in Tier 1.
