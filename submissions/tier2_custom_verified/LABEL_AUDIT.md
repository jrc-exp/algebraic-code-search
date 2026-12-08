# Tier-2 label audit (2026-12-08)

**Short version.** For 103 of the 914 Tier-2 records, the generator matrix stored in this folder is not the code that the record's `provenance` text describes. The distance proofs were run on the described code, so for these records the stored matrix does not carry its own proof. For 98 of them the stored matrix is still covered by a standard rule from another record, one was proved again directly, and for 4 the stored matrix is unverified. No claimed `[n,k,d]` cell is withdrawn. The record files themselves are unchanged; this note and [`label_audit.json`](label_audit.json) are the correction.

## Why the label matters

The provers in [`verifiers/skew_provers/`](../../verifiers/skew_provers/) and [`verifiers/cyclic_bz/`](../../verifiers/cyclic_bz/) only work on a code with a cyclic-type symmetry. They test that symmetry first and stop if it is missing. So a proof was always run on a structured parent code (skew-cyclic, skew quasi-cyclic, cyclic), and every other record is tied to a parent by its `provenance` text: either "the code NAME itself" or "from the code NAME: shorten / delete / append ...".

If the stored matrix is a different code from the one the text names, the proof says nothing about that matrix directly.

## What was tested

| Test | `GF(8)` file (777) | `GF(9)` file (137) |
| :--- | :--- | :--- |
| "skew-cyclic / skew quasi-cyclic / quasi-cyclic code NAME itself": is the stored matrix closed under the named rotation? | 142 tested, 138 yes, **4 no** | 51 tested, 48 yes as worded, 3 yes with a sign (see below) |
| "Construction X code NAME itself": does the stored matrix split into a rotation-closed pair of codes plus a short tail? | 121 tested, 96 yes, **25 no** | not tested |
| "From the code NAME: recipe", parent stored in the same file, recipe is shorten / delete / append zero columns: does the recipe applied to the stored parent give the stored matrix? | 359 tested, 287 yes, **72 no** | 54 tested, 52 yes, **2 no** |
| Not tested: parent not in the file | 2 | 1 |
| Not tested: recipe wording not parsed | 76 | 1 |
| Not tested: any other description | 77 | 30 |
| **Stored matrix does not match its label** | **101** | **2** |

Limits of these tests:

- "Yes" means the structure is there. It does not mean the distance proof was run again.
- The Construction X test is a search for tails of at most 8 columns at either end. A code with a longer tail or a Construction XX shape could be reported as "no" wrongly.
- The 187 untested records (155 over `GF(8)`, 32 over `GF(9)`) are neither confirmed nor flagged.
- Three `GF(9)` records labelled "skew quasi-cyclic" (`[100,12,68]_9`, `[100,14,65]_9`, `[112,14,75]_9`) are closed under the rotation only when the symbols that wrap around are multiplied by `-1`. They are skew quasi-negacyclic. The prover handles that case (`lam = 2` in `stair9q.cpp`), so this is a wording error in the label and is not counted above.

## What the 103 turned out to be

| Status in `label_audit.json` | `GF(8)` | `GF(9)` | Meaning |
| :--- | :---: | :---: | :--- |
| `justified` | 96 | 2 | The stored matrix is a subcode, a shortening or a puncturing of another stored record, or that record with columns appended, and the numbers work out (`d` is still guaranteed). The other record matches its own label, or is itself justified by a chain that ends at one that does. |
| `proved_directly` | 1 | 0 | `[78,24,36]_8`. See below. |
| `matrix_unverified` | 4 | 0 | `[78,37,24]_8`, `[79,38,24]_8`, `[82,25,37]_8`, `[83,25,38]_8`. See below. |

37 of the 103 carry the flag "Tier 2A (Dual-Program ...)" (36 over `GF(8)`, 1 over `GF(9)`). That flag describes the proof of the labelled code. It does not describe the stored matrix.

### `[78,24,36]_8`

The label says skew-cyclic code `S78_24`. The stored matrix is a Construction X code on two plain cyclic codes of length 73: rows 0 to 20 span a `[73,21]` code with a zero tail, rows 21 to 23 extend it to a `[73,24]` code and carry the tail rows `11111`, `12345`, `14567`, which form a `[5,3,3]` code. We proved with `stair8` in plain cyclic mode that the `[73,21]` code has no word of weight 35 or less and the `[73,24]` code none of weight 32 or less. Construction X then gives `d >= min(36, 33 + 3) = 36`. A randomised search found words of weight 36, so `d = 36` for the stored matrix. One program was used for the lower bounds, so this is single-program evidence.

### The four unverified matrices

For these four we found no relation between the stored matrix and any proved code. Two of them are related to each other (stored `[78,37,24]` is a shortening of stored `[79,38,24]`; stored `[82,25,37]` is a puncturing of stored `[83,25,38]`), which leaves two independent unknowns.

- **The cells still stand.** The code each label names can be computed from a parent stored in the same file, and that parent is correctly labelled or justified: `[79,38]` and `[78,37]` by shortening the stored skew-cyclic `[84,43,24]_8`, `[83,25]` by shortening the stored skew-cyclic `[84,26,38]_8`, `[82,25]` by appending a zero column to the stored `[81,25,37]_8`. Those matrices are given as `replacement_rows` in `label_audit.json`.
- **The stored matrices are open.** A Lee-Brickell search of 60,000 rounds on each found words of weight exactly `d` and none lighter. Random codes of the same size, given the same effort, showed words 1 to 3 lighter than `d`. A search like this can find a lighter word. Finding none proves nothing.

Anyone checking these four cells should use `replacement_rows`, or run Magma's `MinimumWeight` on the stored matrices.

## How it happened

This is our reconstruction; the working files of the campaign are not in this repository and we no longer have the original parent files.

The provers refuse input without the symmetry, so the proofs were run on the genuine parents. The step that assembled the published record files then attached, for some cells, a matrix from a different code with the same `[n,k,d]`. By `source_file`, 93 of the 101 `GF(8)` cases come from `records_gpu_skew_gf8.json`, 5 from `records_phase3_gpu_gf8.json`, 2 from `records_skew_gf8_gpu.json` and 1 from `records_fable_gf8.json`. For the "itself" records we cannot restore the labelled matrix, because the parent files are gone.

## Other things the record files do and do not show

- `A_d` is empty on all 914 Tier-2 records.
- `distance_exact` is `true` on 856 records. A codeword of weight exactly `d` is stored (`attaining_word`) for 358 of the 914; we checked that each of those lies in its stored code. For the other 556 the files support `d >=` the stated value and nothing more. A lower bound is all a table entry needs.
- Nothing in Tier 2 has been run through Magma's `MinimumWeight`. The scripts in [`magma_scripts/`](magma_scripts/) would do that on a licensed installation and would settle every point in this note.

## Reproducing the audit

The scripts are in [`verifiers/label_audit/`](../../verifiers/label_audit/README.md) and need Python with NumPy. Each entry of `label_audit.json` gives the record's index in its file, its label, its status and, where it applies, the record and rule that justify it.
