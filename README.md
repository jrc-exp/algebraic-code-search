# Linear Code Records Across All 7 Finite Fields (`GF(2)`–`GF(9)`)

**Author:** Joseph Ryan Crawford, Independent Researcher (`joseph.r.crawford@gmail.com`)  
**Hardware:** Single desktop workstation (AMD Ryzen 7 9800X3D + NVIDIA GeForce RTX 5070 Ti)  
**Release:** `v2.0.1` (December 8, 2026 — audited against live `codetables.de` + 14 contemporary 2026 arXiv/GitHub/Zenodo releases, `457` external cells tracked)

---

## Executive Summary — Strict Two-Tier Evidence Separation

Across all seven finite fields tracked on [`codetables.de`](http://www.codetables.de/BKLC/index.html) (`GF(2)`, `GF(3)`, `GF(4)`, `GF(5)`, `GF(7)`, `GF(8)`, `GF(9)`), our algebraic search and exact-verification pipeline produced **`1,324`** table-improving linear codes. After auditing against **`14` contemporary 2026 arXiv, GitHub, and Zenodo releases** (`457` external cells, including Li–Li–Sun `arXiv:2612.07669`, Duplichan `arXiv:2612.07889`, Seddas et al. `arXiv:2609.37056`, and `nondoli11/classical-code-records` pushed Dec 8, 2026), **`72`** independently rediscovered overlapping cells are explicitly excluded and credited, leaving **`1,252` strictly unique improvements** separated cleanly into two verification tiers:

| Evidence Tier | Count | Fields | Verification Standard | Primary Package |
| :--- | :---: | :--- | :--- | :--- |
| **Tier 1 — Magma Certified (`codetables.de` submission)** | **338** *(332 independent + 6 credited ext.)* | All 7 (`GF(2)`–`GF(9)`) | **Official Magma V2.30-1 `MinimumWeight` + `NumberOfWords` (`338/338` SHA-256 `PASS`)** | [`submissions/tier1_magma_verified/`](submissions/tier1_magma_verified/README.md) |
| **Tier 2A — Dual-Program Independent Exact Proofs** | **362** | `GF(8)` (`k=13..59`), `GF(9)` (`k=12..32`) | Two zero-shared-code exact provers (AVX-512 BZ + independent staircase/enumerator); **above online Magma 120s limit** | [`submissions/tier2_custom_verified/`](submissions/tier2_custom_verified/README.md) |
| **Tier 2B — Single-Program GPU/BZ Exact Proofs** | **552** | `GF(8)` (`k=13..59`), `GF(9)` (`k=12..32`) | Bit-sliced RTX 5070 Ti CUDA exact Brouwer–Zimmermann & Ore-ring provers; **above online Magma 120s limit** | [`submissions/tier2_custom_verified/`](submissions/tier2_custom_verified/README.md) |
| **Total Strictly Unique** | **1,252** | All 7 fields | `0` overlaps across `codetables.de` + all `14` 2026 releases (`72` overlaps excluded) | [`submissions/zenodo/`](submissions/zenodo/) |

> **Why Tier 1 and Tier 2 Are Strictly Separated:** We do not hold a local commercial Magma license; all official Magma verification ran on the public University of Sydney **Magma V2.30-1** online calculator, which enforces a hard **120-second CPU runtime ceiling**. Every single code inside that window (`GF(2)`–`GF(7)`, `GF(8)` at $k \le 12$ plus short $k=13,14$, and `GF(9)` at $k \le 11$ plus short $k=17,18$) passed Magma V2.30-1 and sits in **Tier 1**. Higher-dimension `GF(8)` ($k = 13..59$) and `GF(9)` ($k = 12..32$) codes exceed the 120s online calculator ceiling and are archived cleanly in **Tier 2** with complete generator matrices and open verifier source for independent local-Magma audit.

---

## Technique-to-Results Summary

Full breakdown, mathematical summaries, and headline records live in **[`TECHNIQUE_TO_RESULTS.md`](TECHNIQUE_TO_RESULTS.md)**.

| Technique Family | Fields | Tier 1 (Magma `PASS`) | Tier 2 (2A / 2B) | Total Unique | Primary Implementation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1a. Ore-Ring Skew-Quasi-Cyclic (`F_q[x;theta]/(x^m-1)`)** | `GF(8)`, `GF(9)` | **116** | **836** (`292` / `544`) | **952** | `engines/ore_skew/` |
| **1b. Ore-Ring Skew-Negacyclic (`F_q[x;theta]/(x^m+1)`)** | `GF(9)` | **4** | **3** (`1` / `2`) | **7** | `engines/ore_skew/zen5_skew_hunter.rs`, `engines/ore_skew/ore_ideals/sqn9.py` |
| **2. Cyclic-Prefix BZ & Construction X/XX Campaigns** | `GF(5)`, `GF(8)`, `GF(9)` | **1** | **73** (`69` / `4`) | **74** | `engines/lifting/gf8_campaign.py`, `verifiers/cyclic_bz/` |
| **3. Quadratic Sections, Relative-Trace & Projective Geometry** | `GF(2)`–`GF(5)`, `GF(7)`, `GF(9)` | **88** | 0 | **88** | `engines/algebraic_geometry/quadratic_sections/` |
| **4. Pauli–Gabor & Weyl–Heisenberg Orbit Codes** | `GF(8)` | **18** | 0 | **18** | `engines/algebraic_geometry/pauli_gabor/` |
| **5. Odd-Characteristic Planar / PN-Function Codes** | `GF(3)` | **3** | 0 | **3** | `submissions/tier1_magma_verified/tier1_gf3.json` |
| **6. Abelian & Non-Abelian Group-Algebra Codes** | `GF(4)` | **7** | 0 | **7** | `engines/group_algebras/` |
| **7. CRT Weight-Table QC/QT + Construction X & Column Uplift** | `GF(2)`–`GF(5)`, `GF(7)`, `GF(8)` | **95** | **2** (`0` / `2`) | **97** | `engines/crt_qt/`, `engines/lifting/` |
| **8. Extensions of External Published Parents (Credited)** | `GF(3)`, `GF(4)` | **6** | 0 | **6** | `engines/lifting/chain_lift.py` (5 `GF(4)` from I. Bolívar Centeno incl. Y1 `[191,13,120]_4`; 1 `GF(3)` from `codetables.de`) |
| **TOTAL** | **All 7 fields** | **338** | **914** (`362` / `552`) | **1,252** | [`verifiers/verify_submissions.py`](verifiers/verify_submissions.py) |

### Field-by-Field Scoreboard

| Field | Tier 1 (Magma `PASS`) | Tier 2A (Dual Prover) | Tier 2B (GPU/BZ) | Strictly Unique | Independently Rediscovered (Excluded) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GF(2)`** | **28** | 0 | 0 | **28** | 46 *(33 Li–Li–Sun, 13 Abirached)* |
| **`GF(3)`** | **91** | 0 | 0 | **91** | 0 |
| **`GF(4)`** | **65** | 0 | 0 | **65** | 11 *(Bolívar Centeno)* |
| **`GF(5)`** | **6** | 0 | 0 | **6** | 3 *(Patankar / `vidigoat`)* |
| **`GF(7)`** | **9** | 0 | 0 | **9** | 3 *(Cochinescu)* |
| **`GF(8)`** | **102** | 241 | 536 | **879** | 4 *(`nondoli11`, Dec 8)* |
| **`GF(9)`** | **37** | 121 | 16 | **174** | 5 *(`nondoli11`, Dec 8)* |
| **TOTAL** | **338** | **362** | **552** | **1,252** | **72** |

---

## Quick Verification

```bash
# 1. Run the zero-dependency integrity, SHA-256, Magma-certificate, and prior-art self-check:
python verifiers/verify_submissions.py

# 2. Replay Tier-1 records in official Magma (fast — all 338 already Magma V2.30-1 PASS):
magma submissions/tier1_magma_verified/magma_scripts/verify_tier1_gf8.m
cd submissions/tier1_magma_verified/magma_scripts && magma verify_all_tier1.m

# 3. Separately verify Tier-2 custom-prover records on a local licensed Magma installation:
magma submissions/tier2_custom_verified/magma_scripts/verify_tier2_gf9.m
magma submissions/tier2_custom_verified/magma_scripts/verify_tier2_gf8.m
```

---

## Repository Layout

| Directory / File | Contents |
| :--- | :--- |
| [`submissions/tier1_magma_verified/`](submissions/tier1_magma_verified/README.md) | `codetables.de` submission package: `338` Magma V2.30-1 `PASS` JSON datasets, standalone `.m` verification scripts, SHA-256 Magma certificates, and `SHA256SUMS.txt` |
| [`submissions/tier2_custom_verified/`](submissions/tier2_custom_verified/README.md) | Higher-dimension `GF(8)` (`777`) and `GF(9)` (`137`) generator matrices above online Magma's 120s limit, with Tier 2A/2B metadata and `SHA256SUMS.txt` |
| [`submissions/zenodo/`](submissions/zenodo/) | Zenodo `v2.0.0` metadata and release checksums |
| [`data/`](data/) | Reference `codetables.de` snapshots (`data/codetables/`), 14-source 2026 external floor registry (`data/external_bounds_2026.json`), and official Magma V2.30-1 SHA-256 certificate database (`data/magma_status.json`) |
| [`engines/ore_skew/`](engines/ore_skew/) | Zen 5 AVX-512 (`zen5_skew_hunter.rs`) and Blackwell CUDA (`blackwell_skew89_sa.rs`, `blackwell_cap_hunter.rs`) Ore-ring skew-QC / skew-negacyclic search engines and ideal generators (`ore_ideals/`) |
| [`engines/crt_qt/`](engines/crt_qt/) | Rust + AVX-512 + Blackwell CUDA CRT weight-table QC/QT + Construction X engines (`gf2_hunter/`, `gfq_hunter/`) |
| [`engines/algebraic_geometry/`](engines/algebraic_geometry/) | Quadratic sections, relative-trace, projective geometry (`quadratic_sections/`), and Pauli–Gabor orbit constructions (`pauli_gabor/`) |
| [`engines/group_algebras/`](engines/group_algebras/) | Abelian and non-abelian Frobenius group-algebra ideal search (`abelian_probe.py`, `nonabelian_group_codes.py`) |
| [`engines/lifting/`](engines/lifting/) | Exact column uplift (`uplift_scan.py`, `chain_lift.py`, `shorten_lift.py`) and cyclic Construction X/XX campaigns (`gf8_campaign.py`, `gf8_constructions.py`) |
| [`verifiers/`](verifiers/) | One-command integrity verifier (`verify_submissions.py`), ANSI-C independent verifiers (`ansi_c/`), dual-program cyclic-prefix BZ / staircase provers (`cyclic_bz/`), and bit-sliced CPU/CUDA Ore-ring provers (`skew_provers/`) |
| [`docs/`](docs/) | Algorithmic overview & closed negative censuses ([`APPROACHES.md`](docs/APPROACHES.md)) and 2026 prior-art credits ([`PRIOR_ART_AND_CREDITS.md`](docs/PRIOR_ART_AND_CREDITS.md)) |
| [`TECHNIQUE_TO_RESULTS.md`](TECHNIQUE_TO_RESULTS.md) | Master technique-to-results table and per-family methodology summary |

---

## Authorship, AI Collaboration Disclosure & License

- **Author:** **Joseph Ryan Crawford**, Independent Researcher (`joseph.r.crawford@gmail.com`).
- **Zenodo Archive DOI:** [10.5281/zenodo.24972836](https://doi.org/10.5281/zenodo.24972836) (`v2.0.0`, updating `v1.0.0` [10.5281/zenodo.24865345](https://doi.org/10.5281/zenodo.24865345)).
- **AI Collaboration Disclosure:** Conducted under human mathematical direction in collaboration with frontier AI models (**Google Gemini**, **Anthropic Claude**, and **OpenAI Codex**) for cross-domain algebraic synthesis, Rust/AVX-512/Blackwell CUDA engineering, and independent prior-art auditing. Every Tier-1 record is independently certified by official Magma V2.30-1; every Tier-2 record is accompanied by explicit generator matrices and open verifier source.
- **License:** MIT License ([`LICENSE`](LICENSE)).
