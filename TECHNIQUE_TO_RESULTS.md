# Technique-to-Results Breakdown (1,252 Strictly Unique Linear Code Records)

**Author:** Joseph Ryan Crawford (Independent Researcher, `joseph.r.crawford@gmail.com`)  
**Date:** 2026-12-08  
**Baseline Comparison:** Live `codetables.de` tables across all 7 fields (`GF(2)`–`GF(9)`) **plus** [`data/external_bounds_2026.json`](data/external_bounds_2026.json) (`457` external 2026 cells across `14` arXiv/GitHub/Zenodo sources; `72` independently rediscovered overlapping cells explicitly excluded and credited).

## Evidence Tiers (Strictly Separated)

| Evidence Tier | Count | Fields | Verification Standard | Submission Target |
| :--- | :---: | :--- | :--- | :--- |
| **Tier 1 — Magma Certified** | **338** | `GF(2)`–`GF(9)` (all 7) | Official **Magma V2.30-1** `MinimumWeight` + `NumberOfWords` (`PASS`) | **`codetables.de`** (primary `.m` files), GitHub, Zenodo |
| **Tier 2A — Dual-Program Exact Proofs** | **362** | `GF(8)` (`k>=13`), `GF(9)` (`k>=12`) | Two zero-shared-code exact provers (AVX-512 BZ + independent staircase/enumerator) | **`codetables.de`** (separate Tier-2 `.m` files), GitHub, Zenodo |
| **Tier 2B — Single-Program GPU/BZ Proofs** | **552** | `GF(8)` (`k>=13`), `GF(9)` (`k>=12`) | Bit-sliced RTX 5070 Ti CUDA exact Brouwer–Zimmermann & Ore-ring provers | **`codetables.de`** (separate Tier-2 `.m` files), GitHub, Zenodo |
| **Grand Total (Strictly Unique)** | **1,252** | All 7 fields | `0` overlap with `codetables.de` or 2026 arXiv preprints | — |

---

## Master Technique-to-Results Table

| Technique Family | Fields | Tier 1 (Magma `PASS`) | Tier 2 (Custom Provers: 2A / 2B) | Total Unique | Gains `>= +2` | Headline Records |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1a. Ore-Ring Skew-Quasi-Cyclic Codes (`F_q[x;theta]/(x^m-1)`)** | `GF(8)`, `GF(9)` | **116** | **836** (`292` / `544`) | **952** | 206 | `[126,24,70]_8` (+3), `[126,25,69]_8` (+3), `[106,25,55]_8` (+3) |
| **1b. Ore-Ring Skew-Negacyclic Codes (`F_q[x;theta]/(x^m+1)`)** | `GF(9)` | **4** | **3** (`1` / `2`) | **7** | 0 | `[112,6,91]_9` (+1), `[48,8,33]_9` (+1), `[47,8,32]_9` (+1) |
| **3. Cyclic-Prefix BZ & Construction X/XX Campaigns** | `GF(5)`, `GF(8)`, `GF(9)` | **1** | **73** (`69` / `4`) | **74** | 14 | `[80,27,36]_8` (+3), `[81,27,36]_8` (+2), `[80,26,36]_8` (+2) |
| **4. Quadratic Sections, Relative-Trace & Projective Geometry** | `GF(2)`, `GF(3)`, `GF(4)`, `GF(5)`, `GF(7)`, `GF(9)` | **88** | 0 | **88** | 9 | `[231,10,144]_3` (+2), `[230,10,143]_3` (+2), `[218,19,90]_2` (+2) |
| **5. Pauli–Gabor & Weyl–Heisenberg Orbit Codes** | `GF(8)` | **18** | 0 | **18** | 3 | `[112,7,88]_8` (+2), `[111,7,87]_8` (+2), `[110,7,86]_8` (+2) |
| **6. Odd-Characteristic Planar / PN-Function Codes** | `GF(3)` | **3** | 0 | **3** | 0 | `[219,11,132]_3` (+1), `[208,11,124]_3` (+1), `[197,11,116]_3` (+1) |
| **7. Abelian & Non-Abelian Group-Algebra Codes** | `GF(4)` | **7** | 0 | **7** | 0 | `[231,10,156]_4` (+1), `[230,10,155]_4` (+1), `[229,10,154]_4` (+1) |
| **8. CRT Weight-Table QC/QT + Construction X & Column Uplift** | `GF(2)`, `GF(3)`, `GF(4)`, `GF(5)`, `GF(7)`, `GF(8)` | **95** | **2** (`0` / `2`) | **97** | 5 | `[210,13,120]_3` (+2), `[209,13,119]_3` (+2), `[176,10,116]_4` (+2) |
| **9. Extensions of External Published Parents (Credited)** | `GF(3)`, `GF(4)` | **6** | 0 | **6** | 0 | `[191,13,120]_4` (+2 Grassl / +1 2026), `[196,13,123]_4` (+1), `[194,14,120]_4` (+1) |
| **TOTAL** | **All 7 fields** | **338** | **914** (`362` / `552`) | **1,252** | **237** | — |

---

## Field-by-Field Summary

| Field | Tier 1 (Magma `PASS`) | Tier 2A (Dual Prover) | Tier 2B (GPU/BZ Prover) | Total Unique | Gains `>= +2` | Max Gain | Tier-1 `k` Range | Tier-2 `k` Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GF(2)`** | **28** | 0 | 0 | **28** | 4 | +2 | `17..26` | — |
| **`GF(3)`** | **91** | 0 | 0 | **91** | 7 | +2 | `10..17` | — |
| **`GF(4)`** | **65** | 0 | 0 | **65** | 3 | +2 | `9..15` | — |
| **`GF(5)`** | **6** | 0 | 0 | **6** | 0 | +1 | `6..11` | — |
| **`GF(7)`** | **9** | 0 | 0 | **9** | 0 | +1 | `8..15` | — |
| **`GF(8)`** | **102** | 241 | 536 | **879** | 223 | +3 | `7..14` | `13..59` |
| **`GF(9)`** | **37** | 121 | 16 | **174** | 0 | +1 | `5..18` | `12..32` |

---

## How Each Technique Group Works

1. **Ore-Ring Skew-Quasi-Cyclic (`1a`) & Skew-Negacyclic (`1b`) Codes (`engines/ore_skew/zen5_skew_hunter.rs`, `engines/ore_skew/blackwell_skew89_sa.rs`, `engines/ore_skew/ore_ideals/`):**  
   Replaces commutative cyclic shifts with left ideals in non-commutative Ore polynomial rings $\mathbb{F}_q[x; \theta]/(x^m \pm 1)$ twisted by the Frobenius automorphism $\theta(a) = a^p$. Systematic-ideal RREF on Block 0 eliminates rank-deficient waste; bit-sliced Zen 5 AVX-512 (`VPTERNLOGQ` + `VPOPCNTQ`) evaluates up to `56.8M` candidate codes/s (`8.59B` words/s/core exact), while Blackwell RTX 5070 Ti Exact-`(d_min, -A_d)` simulated annealing jointly optimizes optional free tail columns (`tail = 0..3`) and triggers bit-sliced 1-column projective uplift across flat-step bounds.
2. **Ore-Ring Nested Construction X (`engines/ore_skew/ore_ideals/xnest.py`, `xnest9.py`):**  
   Pairs nested left ideals $I \subset J$ in $\mathbb{F}_q[x; \theta]/(x^m - 1)$ with small-dimension auxiliary codes to punch across distance barriers at intermediate rates ($k = 13..59$ in `GF(8)`).
3. **Cyclic-Prefix Brouwer–Zimmermann & Construction X/XX Campaigns (`3`) (`engines/lifting/gf8_campaign.py`, `verifiers/cyclic_bz/`):**  
   Exhaustive cyclic-code censuses at $n=73$ (`GF(8)`) and $n=91$ (`GF(9)`) paired with Construction X/XX tails and dual-program zero-shared-code exact distance proofs (`verify_gf8_cyclic.cpp`, `fable_cyclic_check*.cpp`).
4. **Quadratic Sections, Relative-Trace & Projective Geometry (`4`) (`engines/algebraic_geometry/quadratic_sections/`):**  
   Structured algebraic constructions from quadratic sections of finite projective spaces, inversion-trace / circle-sign selections, relative-trace projections, and completion/exchange splits — producing ultra-clean Tier-1 Magma records across `GF(2)`, `GF(3)`, `GF(4)`, `GF(5)`, `GF(7)`, and `GF(9)`.
5. **Pauli–Gabor & Weyl–Heisenberg Orbit Codes (`5`) (`engines/algebraic_geometry/pauli_gabor/`):**  
   Finite Heisenberg–Weyl / Pauli–Gabor group orbits in `GF(8)` and `GF(9)`, capturing structured low-dimension and high-rate dual codes.
6. **Odd-Characteristic Planar / PN-Function Codes (`6`):**  
   Linear codes built from planar / Coulter–Matthews power functions over $\mathbb{F}_{3^m}$, landing directly in Magma-fast `GF(3)` cells (`[219,11,132]_3`, `[208,11,124]_3`, `[197,11,116]_3`).
7. **Abelian & Non-Abelian Group-Algebra Codes (`7`) (`engines/group_algebras/abelian_probe.py`, `nonabelian_group_codes.py`):**  
   Ideals and orbit-selected subcodes in commutative and non-abelian Frobenius group algebras such as $\mathbb{F}_4[C_{15} \times C_{15}]$, $\mathbb{F}_4[C_{11} \rtimes C_5]$, and $\mathbb{F}_5[C_7 \rtimes C_6]$.
8. **CRT Weight-Table Quasi-Cyclic / Quasi-Twisted + Construction X & Column Uplift (`8`) (`engines/crt_qt/`, `engines/lifting/`):**  
   Chinese Remainder Theorem weight-table decomposition of $\mathbb{F}_q[x]/(h(x))$ with descending orbit-strata pruning, exact branch-and-bound Construction X tails, and exact 1-column projective uplift / smart puncturing (`uplift_scan.py`, `chain_lift.py`, `shorten_lift.py`).
9. **Extensions of External Published Parents (`9`) (`engines/lifting/chain_lift.py`):**  
   Explicitly separated and credited derivations built on publicly released parent matrices: **5 `GF(4)` codes** (`[196,13,123]_4` from `[195,13,122]_4`; `[192,14,118]_4`, `[193,14,119]_4`, `[194,14,120]_4` and its 2-dual-word Construction Y1 hyperplane subcode `[191,13,120]_4` from `[191,14,117]_4`) built on Ignacio Bolívar Centeno's public matrices ([DOI 10.5281/zenodo.23989998](https://doi.org/10.5281/zenodo.23989998)), and **1 `GF(3)` code** (`[190,12,109]_3`) extending a public `codetables.de` parent (`[182,12,105]_3`).
