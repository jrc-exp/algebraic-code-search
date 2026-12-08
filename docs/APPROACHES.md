# Search Approaches and Negative Results

This page describes the search programs and distance provers used in the December 2026 campaign, and the searches that found nothing. The constructions are from the literature; sources are in [`PRIOR_ART_AND_CREDITS.md`](PRIOR_ART_AND_CREDITS.md). Performance figures are measurements on our one machine. Statements of the form "the best cyclic code has distance exactly `d`" come from our own programs and have not been checked by anyone else.

---

## 1. Constructions and search programs

### Approach A — Skew quasi-cyclic and skew negacyclic codes (`GF(8)`, `GF(9)`)
- **Code:** `engines/ore_skew/zen5_skew_hunter.rs`, `engines/ore_skew/blackwell_skew89_sa.rs`, `engines/ore_skew/blackwell_cap_hunter.rs`, `engines/ore_skew/ore_ideals/`, `verifiers/skew_provers/`.
- **Idea (Boucher, Geiselmann, Ulmer 2007; Abualrub, Ghrayeb, Aydin, Siap 2010):** Replace commutative cyclic shifts with left ideals in non-commutative Ore polynomial rings $\mathbb{F}_q[x; \theta]/(x^m \pm 1)$ twisted by the Frobenius automorphism $\theta(a) = a^p$ ($\theta(a) = a^2$ over `GF(8)`, $\theta(a) = a^3$ over `GF(9)`). Because $x^m - 1$ admits far richer non-unique right-factorizations in an Ore ring than in a commutative polynomial ring, there are many more skew quasi-cyclic and skew negacyclic codes to search than cyclic ones. This observation is from the papers cited.
- **What our programs do:**
  1. **Systematic-Ideal RREF on Block 0:** Pre-reduce Block 0 ideals to eliminate rank-deficient candidates before evaluation.
  2. **Zen 5 AVX-512 Bit-Sliced Enumeration:** Represent `GF(8)` as 3 bitplanes and `GF(9)` as 4 bitplanes (`c0, c1` in `GF(3)`), using `VPTERNLOGQ` and `VPOPCNTQ` to evaluate up to `56.8M` candidate codes/s (`8.59B` words/s/core exact) on an AMD Ryzen 7 9800X3D.
  3. **Blackwell CUDA Exact-`(d_min, -A_d)` Simulated Annealing (`sm_120`):** Jointly optimizes skew-QC blocks together with optional free tail columns (`tail = 0..3`) and triggers bit-sliced 1-column projective uplift across flat-step bounds.
  4. **Nested Ore-Ring Construction X (`ore_ideals/xnest.py`, `xnest9.py`):** Pairs nested left ideals $I \subset J$ with auxiliary tails across intermediate dimensions ($k = 13..59$).
- **Result:** `959` records (`120` Tier 1, checked in Magma; `839` Tier 2, checked only with our programs). The three `+3` gains `[126,24,70]_8`, `[126,25,69]_8`, `[106,25,55]_8` are Tier 2B: one GPU program, no Magma check.

### Approach B — Quasi-cyclic / quasi-twisted search through the CRT decomposition (`GF(2)`–`GF(8)`)
- **Code:** `engines/crt_qt/gf2_hunter/`, `engines/crt_qt/gfq_hunter/`, `engines/lifting/`.
- **Idea (Ling and Solé 2001; Aydin, Siap, Ray-Chaudhuri 2001):** For a 1-generator quasi-cyclic (`x^m - 1`) or quasi-twisted (`x^m - \lambda`) code of index $\ell$ and dimension $k = \deg(h)$, Chinese Remainder Theorem (CRT) decomposition splits $\mathbb{F}_q[x]/(h)$ into independent finite-field components $\prod_i \mathbb{F}_{q^{d_i}}$.
  1. Precompute a single-block exact Hamming-weight lookup table `W[u]` of size $q^k$ (fits in 96 MB 3D V-Cache for `GF(2) k<=26`, `GF(3) k<=16`, `GF(4) k<=13`, `GF(7) k<=9`, and in 16 GB GDDR7 up to `GF(3) k=17`, `GF(4) k=15`, `GF(7) k=10`).
  2. **Discrete-Log Coalesced Inner-Factor Duplication (`w_log`):** Re-index the innermost CRT factor $\mathbb{F}_{q_L}^*$ by discrete logarithm and duplicate to length $2(q_L - 1)$ so multiplying a row by block polynomial $f_b$ becomes a coalesced warp read at a constant offset.
  3. **CRT-Sparse Witness Sorting + Per-Warp Kill-Row Cache:** Sort outer CRT strata by nonzero component count and row minimum weight, caching the rejecting row per warp so bad SA moves abort immediately.
  4. **Decoupled Construction X & Projective Tail Solvers:** Anneal the core subcode on GPU, then solve the exact minimum tail over $\mathrm{PG}(r-1, q)$ ($r \in \{1,2,3\}$) by closed-form and branch-and-bound solvers.
- **Result:** `97` records (`95` Tier 1 + `2` Tier 2), including `+2` gains `[210,13,120]_3`, `[209,13,119]_3`, `[176,10,116]_4`.

### Approach C — "Quadratic sections", relative trace, projective geometry (`GF(2)`–`GF(5)`, `GF(7)`, `GF(9)`)
- **Code:** `engines/algebraic_geometry/quadratic_sections/`.
- **Idea:** Construct linear codes from quadratic sections of finite projective spaces, inversion-trace and circle-sign selections, relative-trace projections from extension fields, and completion/exchange splits.
- **Prior work:** The binary codes here include codes built on the dual of the Melas code. Li, Li and Sun (`arXiv:2612.07669`, 4 December 2026) construct binary codes from the dual of the Melas code with proved distance bounds; 33 of our binary cells coincided with theirs and are not counted. We have not compared the constructions in detail.
- **Result:** `88` Tier-1 records across six fields (`GF(2)`, `GF(3)`, `GF(4)`, `GF(5)`, `GF(7)`, `GF(9)`), including `+2` gains `[231,10,144]_3`, `[230,10,143]_3`, `[218,19,90]_2`.

### Approach D — Cyclic codes, the staircase provers, and Construction X/XX (`GF(8)`, `GF(9)`)
- **Code:** `engines/lifting/gf8_campaign.py`, `engines/lifting/gf8_constructions.py`, `verifiers/cyclic_bz/`.
- **Idea (Scott Duplichan, 2026):** This approach is his binary cyclic campaign moved to `GF(8)` and `GF(9)`. The staircase bound below is his theorem (*An Exact Minimum-Distance Algorithm for Binary Cyclic Codes*, September 2026, and *Theory of Operation*, Theorem 2.2; Zenodo [10.5281/zenodo.24792742](https://doi.org/10.5281/zenodo.24792742)). Above the exhaustive $q^k$ wall ($k = 21..28$ over `GF(8)` where $8^{27} \approx 2.4 \times 10^{24}$), exploit cyclicity via the cycle lemma: any nonzero codeword of weight $\le F$ has a cyclic shift whose every prefix of length $p$ has weight $\le \lfloor p F / n \rfloor$, forcing long zero runs (a staircase profile).
  - What we changed: the search walks the coordinates one at a time, branches on zero or nonzero, and shortens the code on each zero ("zero forcing"). Duplichan instead enumerates messages on an information set. The same search is used for skew-cyclic codes in `verifiers/skew_provers/`, where the Frobenius twist does not change which coordinates are nonzero.
  - Two separately written C++ programs check each cyclic code: `verify_gf8_cyclic.cpp` (information-set enumeration with the classical one-window bound) and `fable_cyclic_check2.cpp` (staircase) for `GF(8)`; `fable_cyclic_check_gf9.cpp` and `fable_cyclic_check_gf9_b.cpp` for `GF(9)`, which are two enumerations resting on the same staircase theorem. Runs take seconds to minutes on 8 cores.
  - Construction X and XX on nested pairs of these cyclic codes turn a few good cyclic codes into several dozen table cells.
- **Result:** `74` records (`1` Tier 1 + `73` Tier 2, of which `69` were checked by two programs), including `[80,27,36]_8` (`+3`, Tier 2A).

### Approach E — "Pauli–Gabor" orbits, planar functions, group algebras, column extension
- **Code:** `engines/algebraic_geometry/pauli_gabor/`, `engines/group_algebras/`, `engines/lifting/{uplift_scan.py, chain_lift.py, shorten_lift.py}`.
- **Result:**
  - **Heisenberg group orbits (`GF(8)`):** `18` Tier-1 records (including `+2` gains `[112,7,88]_8`, `[111,7,87]_8`, `[110,7,86]_8`).
  - **Planar functions (`GF(3)`; Carlet, Ding, Yuan 2005):** `3` Tier-1 records (`[219,11,132]_3`, `[208,11,124]_3`, `[197,11,116]_3`).
  - **Group algebras (`GF(4)`; Akre et al. 2021, Yu et al. 2024, 2026):** `7` Tier-1 records (e.g., $\mathbb{F}_4[C_{15} \times C_{15}]$ chained via `chain_lift.py` to `[229–231, 10, 154–156]_4`, plus $\mathbb{F}_4[C_{11} \rtimes C_5]$).
  - **Column extension (Kohnert 2007):** Multi-step column extension (`chain_lift.py`) of matrices that tie the table, plus 6 extensions of matrices published by others, credited in [`PRIOR_ART_AND_CREDITS.md`](PRIOR_ART_AND_CREDITS.md).

---

## 2. Censuses and negative results

Searches that we ran to the end. "Exactly" below means: according to our own provers, the same ones behind Tier 2. None of these statements has been checked in Magma or by anyone else, so treat them as reports, not as theorems.

1. **Exact `GF(8)` Length-73 Cyclic Censuses (`verifiers/cyclic_bz/audit_gf8_campaign.py`):**
   - **`[73, 21]_8`:** Maximum cyclic minimum distance is **exactly `37`** (all `346,104` generators / `14,421` multiplier orbits settled; `8` orbits attain `37`).
   - **`[73, 22]_8`:** Maximum cyclic minimum distance is **exactly `36`** (all `346,104` generators / `14,421` multiplier orbits settled; `5` orbits attain `36`).
   - **`[73, 18]_8` & `[73, 19]_8`:** Maximum cyclic distances are at most `40` and `39` (`134,596` generators each; `12` orbits attain `39` at `k=19`).
2. **Exact `GF(9)` Length-91 Cyclic Censuses (`verifiers/cyclic_bz/fable_cyclic_check_gf9.cpp`):**
   - **`[91, 15]_9` (`5,973` classes):** Closed at `d = 57` (`117` optimal classes; `1` unique class extends via `(x-1)` supercode to `[92, 16, 57]_9` and `[93, 16, 57]_9`).
   - **`[91, 16]_9` (`5,973` classes):** Closed at `d = 56` (no direct cyclic beats table).
   - **`[91, 18]_9` (`24,829` classes):** Closed at **exact best cyclic `d = 54`** (`4` multiplier classes; `0` timeouts; no cyclic `[91, 18, 55]_9` exists).
   - **`[91, 19]_9` (`24,829` classes):** Closed at `d <= 53`.
3. **Exact Binary 3-Block `[189, 22]_2` QC Census:**
   - Exhaustive lift across all `168` degree-22 check polynomials (`30` multiplier patterns) proves the maximum distance of 1-generator 3-block length-63 binary QC codes at `[189, 22]_2` is **exactly `72`**.
4. **Construction XX on Independently Annealed Ties (`engines/lifting/phase3_xx_combiner.py`):**
   - Auditing `582` banked matrices produced `0` codimension-`1..3` pairs in `GF(2)`/`GF(3)` and `56` in `GF(4)`, all of which had explicit witnesses at or below public floors. Construction XX requires deliberate same-parent subcode lattices rather than independently annealed matrices.
5. **Widened `GF(4)` `m = 51` (`\ell = 3, 4`, all `29` factor patterns, `r_ext = 0..3`):**
   - Settled `m = 51, \ell = 4, k = 8..12` and `\ell = 3, k = 9..11` as ties (`[204, 9, 140]_4`, `[204, 10, 136]_4`; `0/43` liftable via `chain_lift.py`).
6. **Raw Low-Dimension Cyclic Lattices (`GF(4) n=63, 85`; `GF(3) n=80, 121`):**
   - Exact enumeration confirmed `codetables.de` already equals or exceeds the best cyclic code at `19/27` tested dimensions (`0` beats).
7. **Other `GF(8)` Odd Lengths Screened:**
   - Lengths `89, 103, 127` at `k = 11..24` yielded explicit counterexamples on every representative screened.
