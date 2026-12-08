# Tier 2 Archive: 914 Custom-Prover Verified Linear Codes (`GF(8)` & `GF(9)`)

**Author:** Joseph Ryan Crawford (Independent Researcher, `joseph.r.crawford@gmail.com`)  
**Date:** 2026-12-08  
**Important Evidence Notice:** None of the codes in this folder are claimed as official Magma `MinimumWeight` certifications. They are strictly separated from [`../tier1_magma_verified/`](../tier1_magma_verified/README.md) (`337` official Magma V2.30-1 `PASS` codes).

---

## Why Online Magma V2.30-1 Could Not Certify These Codes

All Tier-1 verification in this project was performed on the public University of Sydney **Magma V2.30-1** online calculator, which enforces a hard **120-second CPU time limit** and memory cap per invocation (we do not hold a local commercial Magma license).

We empirically measured Magma V2.30-1's exact `MinimumWeight` ceiling on our codes:

| Field | Empirical Online Magma V2.30-1 `MinimumWeight` Ceiling | Tier-2 `k` Range in This Archive | Projective Codeword Space `(q^k - 1)/(q - 1)` | Why Online Magma Times Out |
| :--- | :--- | :---: | :--- | :--- |
| **`GF(8)`** | `k <= 11` (all `n <= 128`, `0.3–30 s`), `k = 12` (`n <= 119`, `18–63 s`), and short `k = 13..14` | **`k = 13..59`** (`777` codes) | `7.85e10` (`k=13`) up to `2.7e52` (`k=59`) | Beyond the 120s online boundary, Brouwer–Zimmermann information-set enumeration in the online sandbox times out before lower bound meets upper bound. |
| **`GF(9)`** | `k <= 9` (all `n <= 128`, `0.4–30 s`), short `k = 10..11`, and short `k = 17..18` | **`k = 12..32`** (`137` codes) | `3.53e10` (`k=12`) up to `4.2e29` (`k=32`) | Same 120s online calculator ceiling; `MinimumWeight` cannot close the BZ gap in 120s, though Magma confirms `Length`, `Dimension`, `Rank`, and attaining-word membership in `< 0.2 s`. |

There is **zero `(q, n, k)` overlap** between Tier 1 and Tier 2: every single code discovered inside online Magma's 120-second runtime envelope was certified in Magma V2.30-1 and placed in Tier 1.

---

## How These Codes Were Independently Verified (Sub-Tiers 2A and 2B)

Rather than reporting unverified heuristic bounds, every code in this archive was proven by custom exact bit-sliced Brouwer–Zimmermann / exhaustive provers on local hardware (AMD Ryzen 7 9800X3D Zen 5 AVX-512 + NVIDIA RTX 5070 Ti Blackwell CUDA), and further split into two transparency sub-tiers:

| Sub-Tier | `GF(8)` | `GF(9)` | Total | Prover Architecture & Audit Trail |
| :--- | :---: | :---: | :---: | :--- |
| **Tier 2A — Dual-Program Independent Exact Proofs** | **241** | **121** | **362** | Proven independently by **two zero-shared-code exact provers** (e.g., AVX-512 bit-sliced cyclic-prefix Brouwer–Zimmermann `verifiers/cyclic_bz/verify_gf8_cyclic.cpp` / `verifiers/skew_provers/skew_verify*.rs` + independent zero-forcing staircase / message-enumeration provers `verifiers/cyclic_bz/fable_cyclic_check*.cpp`, `verifiers/skew_provers/stair*.cpp`), plus raw-matrix recipe re-derivation with mutation tests (`40/40` `GF(8)`, `32/32` `GF(9)` caught) and Magma rank/attaining-word membership checks. |
| **Tier 2B — Single-Program GPU/BZ Exact Proofs** | **536** | **16** | **552** | Proven by custom bit-sliced RTX 5070 Ti CUDA Brouwer–Zimmermann & exhaustive Ore-ring provers (`verifiers/skew_provers/skew_gpu_prover*.rs`, `engines/ore_skew/ore_ideals/`), cross-validated against Magma V2.30-1 on lower-dimension test cases (`0` discrepancies across all validation checks), plus Magma closure/rank checks. |
| **Total Tier 2** | **777** | **137** | **914** | Complete `k x n` generator matrices included in `tier2_gf8_777.json` and `tier2_gf9_137.json`. |

## Field Representations

- **`GF(8)`:** `ext<GF(2) | x^3 + x + 1>`, digit `0..7` = `c0 + 2*c1 + 4*c2` for `c0 + c1*w + c2*w^2`.
- **`GF(9)`:** `ext<GF(3) | x^2 + 2*x + 2>` (`t^2 = t + 1`), digit `0..8` = `c0 + 3*c1` for `c0 + c1*t`.

## Ready-to-Run Local-Magma Verification Scripts

Standalone Magma scripts (using the exact same compact encoding and field polynomials as Tier 1, sorted by `(k, n)` ascending so the lowest-dimension cases just beyond the online 120s boundary verify first) are included in `magma_scripts/`:
- `magma_scripts/verify_tier2_gf8.m` (`777` codes, `GF(8)`, `k = 13..59`)
- `magma_scripts/verify_tier2_gf9.m` (`137` codes, `GF(9)`, `k = 12..32`)

```bash
# On a local licensed Magma installation (separate from the fast Tier-1 scripts):
magma magma_scripts/verify_tier2_gf9.m
magma magma_scripts/verify_tier2_gf8.m
```

Every generator matrix in `tier2_gf8_777.json`, `tier2_gf9_137.json`, and `magma_scripts/` is self-contained and ready for third-party verification by researchers with local licensed Magma, GAP/GUAVA, or independent GPU provers. Any code promoted via local Magma `MinimumWeight` can be moved cleanly into Tier 1.
