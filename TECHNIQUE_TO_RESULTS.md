# Results by Search Family (1,252 Records)

**Author:** Joseph Ryan Crawford (Independent Researcher, `joseph.r.crawford@gmail.com`)  
**Date:** 2026-12-08  
**Compared against:** our December 2026 snapshot of `codetables.de` for all 7 fields, and [`data/external_bounds_2026.json`](data/external_bounds_2026.json) (`457` cells from the 2026 releases listed in [`docs/PRIOR_ART_AND_CREDITS.md`](docs/PRIOR_ART_AND_CREDITS.md)). `72` of our cells are left out because one of those releases already has the same or a better distance.

The family names below are working names for search programs. None is claimed as a new construction; see [`docs/PRIOR_ART_AND_CREDITS.md`](docs/PRIOR_ART_AND_CREDITS.md) for sources. The numbers match the `technique` field in the record files (there is no family 2).

## Evidence tiers

| Evidence tier | Count | Fields | How the distance was checked |
| :--- | :---: | :--- | :--- |
| **Tier 1 — Magma** | **338** | `GF(2)`–`GF(9)` (all 7) | `MinimumWeight` + `NumberOfWords` in Magma V2.30-1 (public online calculator) |
| **Tier 2A — two of our programs** | **362** | `GF(8)` (`k>=13`), `GF(9)` (`k>=12`) | Two separately written programs agree; in most cases both rest on the same staircase theorem (Duplichan 2026). Not checked in Magma. |
| **Tier 2B — one of our programs** | **552** | `GF(8)` (`k>=13`), `GF(9)` (`k>=12`) | One GPU program using the same staircase search. Not checked in Magma. |
| **Total** | **1,252** | All 7 fields | |

Every Tier-2 record states in its `basis` field how its matrix is built, and `verifiers/label_audit/check_basis.py` tests all 914 against that statement.

---

## Counts by family

"Gain" is the stated distance minus the lower bound in our table snapshot.

| Search family | Fields | Tier 1 (Magma) | Tier 2 (2A / 2B) | Total | Gain `>= +2` | Largest gains |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1a. Skew quasi-cyclic codes (`F_q[x;theta]/(x^m-1)`)** | `GF(8)`, `GF(9)` | **113** | **828** (`284` / `544`) | **941** | 206 | `[126,24,70]_8` (+3), `[126,25,69]_8` (+3), `[106,25,55]_8` (+3), all Tier 2 |
| **1b. Skew negacyclic and skew quasi-negacyclic codes (`F_q[x;theta]/(x^m+1)`)** | `GF(9)` | **7** | **11** (`9` / `2`) | **18** | 0 | `[112,6,91]_9` (+1), `[48,8,33]_9` (+1), `[47,8,32]_9` (+1) |
| **3. Cyclic codes with Construction X/XX** | `GF(5)`, `GF(8)`, `GF(9)` | **1** | **73** (`69` / `4`) | **74** | 14 | `[80,27,36]_8` (+3), `[81,27,36]_8` (+2), `[80,26,36]_8` (+2), all Tier 2 |
| **4. "Quadratic sections", relative trace, projective geometry** | `GF(2)`, `GF(3)`, `GF(4)`, `GF(5)`, `GF(7)`, `GF(9)` | **88** | 0 | **88** | 9 | `[231,10,144]_3` (+2), `[230,10,143]_3` (+2), `[218,19,90]_2` (+2) |
| **5. "Pauli–Gabor" (Heisenberg group orbit) codes** | `GF(8)` | **18** | 0 | **18** | 3 | `[112,7,88]_8` (+2), `[111,7,87]_8` (+2), `[110,7,86]_8` (+2) |
| **6. Codes from planar functions** | `GF(3)` | **3** | 0 | **3** | 0 | `[219,11,132]_3` (+1), `[208,11,124]_3` (+1), `[197,11,116]_3` (+1) |
| **7. Group-algebra codes** | `GF(4)` | **7** | 0 | **7** | 0 | `[231,10,156]_4` (+1), `[230,10,155]_4` (+1), `[229,10,154]_4` (+1) |
| **8. Quasi-cyclic / quasi-twisted search with Construction X and column extension** | `GF(2)`, `GF(3)`, `GF(4)`, `GF(5)`, `GF(7)`, `GF(8)` | **95** | **2** (`0` / `2`) | **97** | 5 | `[210,13,120]_3` (+2), `[209,13,119]_3` (+2), `[176,10,116]_4` (+2) |
| **9. Extensions of matrices published by others (credited)** | `GF(3)`, `GF(4)` | **6** | 0 | **6** | 0 | `[191,13,120]_4` (+2 over the table, +1 over Bolívar Centeno's release), `[196,13,123]_4` (+1), `[194,14,120]_4` (+1) |
| **Total** | **All 7 fields** | **338** | **914** (`362` / `552`) | **1,252** | **237** | |

Every gain of `+3`, and 220 of the 237 gains of `+2` or more, are in Tier 2 and so have not been checked in Magma.

---

## By field

| Field | Tier 1 (Magma) | Tier 2A | Tier 2B | Total | Gain `>= +2` | Largest gain | Tier-1 `k` range | Tier-2 `k` range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GF(2)`** | **28** | 0 | 0 | **28** | 4 | +2 | `17..26` | — |
| **`GF(3)`** | **91** | 0 | 0 | **91** | 7 | +2 | `10..17` | — |
| **`GF(4)`** | **65** | 0 | 0 | **65** | 3 | +2 | `9..15` | — |
| **`GF(5)`** | **6** | 0 | 0 | **6** | 0 | +1 | `6..11` | — |
| **`GF(7)`** | **9** | 0 | 0 | **9** | 0 | +1 | `8..15` | — |
| **`GF(8)`** | **102** | 241 | 536 | **879** | 223 | +3 | `7..14` | `13..59` |
| **`GF(9)`** | **37** | 121 | 16 | **174** | 0 | +1 | `5..18` | `12..32` |

---

## What each family is

1. **Skew quasi-cyclic (`1a`) and skew negacyclic (`1b`) codes** (`engines/ore_skew/`).  
   Left ideals in the skew polynomial ring $\mathbb{F}_q[x; \theta]/(x^m \pm 1)$, with $\theta$ the Frobenius map. Skew-cyclic codes are due to Boucher, Geiselmann and Ulmer (2007) and skew quasi-cyclic codes to Abualrub, Ghrayeb, Aydin and Siap (2010). Our part is a fast search: bit-sliced AVX-512 evaluation on the CPU, and simulated annealing on the GPU over the code together with up to 3 free extra columns. The search also pairs nested ideals $I \subset J$ with a short auxiliary code (Construction X, `ore_ideals/xnest.py`, `xnest9.py`).
2. **Cyclic codes with Construction X/XX (`3`)** (`engines/lifting/gf8_campaign.py`, `verifiers/cyclic_bz/`).  
   A census of cyclic codes of length 73 over `GF(8)` and length 91 over `GF(9)`, combined by Construction X (Sloane, Reddy, Chen 1972) and XX (Alltop 1984). The distances of the cyclic codes are proved with the staircase theorem of Duplichan (2026). This family follows his binary campaign closely, moved to `GF(8)` and `GF(9)`.
3. **"Quadratic sections", relative trace, projective geometry (`4`)** (`engines/algebraic_geometry/quadratic_sections/`).  
   Codes whose coordinates are points of a finite geometry and whose words are traces of low-degree functions, followed by edits of the point set. At least two of its binary records are described in their `provenance` as built on the dual of the Melas code; Li, Li and Sun (`arXiv:2612.07669`) construct binary codes from that code with proved distance bounds. All records of this family are Tier 1.
4. **"Pauli–Gabor" codes (`5`)** (`engines/algebraic_geometry/pauli_gabor/`).  
   Codes built from orbits of a finite Heisenberg group over `GF(8)`. All records are Tier 1.
5. **Codes from planar functions (`6`).**  
   Linear codes from planar (perfect nonlinear) power functions over $\mathbb{F}_{3^m}$, a family introduced by Carlet, Ding and Yuan (2005). Three `GF(3)` records, all Tier 1.
6. **Group-algebra codes (`7`)** (`engines/group_algebras/`).  
   Ideals and subcodes in group algebras such as $\mathbb{F}_4[C_{15} \times C_{15}]$ and $\mathbb{F}_4[C_{11} \rtimes C_5]$, following Akre et al. (2021) and Yu et al. (2024, 2026). All records are Tier 1.
7. **Quasi-cyclic / quasi-twisted search with Construction X and column extension (`8`)** (`engines/crt_qt/`, `engines/lifting/`).  
   One-generator quasi-cyclic and quasi-twisted codes, searched through the Chinese-remainder decomposition of $\mathbb{F}_q[x]/(h(x))$ (Ling and Solé 2001) with a precomputed weight table, then extended by Construction X tails and by columns chosen from minimum-weight words (Kohnert 2007).
8. **Extensions of matrices published by others (`9`)** (`engines/lifting/chain_lift.py`).  
   **5 `GF(4)` codes** built on Ignacio Bolívar Centeno's public matrices ([DOI 10.5281/zenodo.23989998](https://doi.org/10.5281/zenodo.23989998)): `[196,13,123]_4` from his `[195,13,122]_4`; `[192,14,118]_4`, `[193,14,119]_4`, `[194,14,120]_4` from his `[191,14,117]_4`; and `[191,13,120]_4`, a Construction Y1 subcode of the last. **1 `GF(3)` code**, `[190,12,109]_3`, extends a `codetables.de` construction of `[182,12,105]_3`. Most of each of these matrices is someone else's work.
