# Tier 1 Submission Package: 338 Official Magma V2.30-1 `PASS` Linear Codes (`GF(2)`–`GF(9)`)

**Author:** Joseph Ryan Crawford (Independent Researcher, `joseph.r.crawford@gmail.com`)  
**Date:** 2026-12-08  
**Verification Standard:** 100% independently verified by **Magma V2.30-1** (`Length(C)`, `Dimension(C)`, `Rank(M)`, `MinimumWeight(C)`, and `NumberOfWords(C, d)`).  
**Prior-Art Discipline:** Every code strictly exceeds both live `codetables.de` bounds and our tracked 2026 arXiv/GitHub/Zenodo prior-art database (`data/external_bounds_2026.json`, `457` cells across `14` sources including Li–Li–Sun `arXiv:2612.07669`, Duplichan `arXiv:2612.07889`, Seddas et al. `arXiv:2609.37056`, `nondoli11/classical-code-records` `2026-12-08`, Polloli, Bendkule, and Bolívar Centeno).

## Field Breakdown

| Field | Tier-1 Magma `PASS` | Gains `>= +2` | Max Gain | `k` Range | Magma Verification Script | JSON Data |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`GF(2)`** | **28** | 4 | +2 | `17..26` | `magma_scripts/verify_tier1_gf2.m` | `tier1_gf2.json` |
| **`GF(3)`** | **91** | 7 | +2 | `10..17` | `magma_scripts/verify_tier1_gf3.m` | `tier1_gf3.json` |
| **`GF(4)`** | **65** | 3 | +2 | `9..15` | `magma_scripts/verify_tier1_gf4.m` | `tier1_gf4.json` |
| **`GF(5)`** | **6** | 0 | +1 | `6..11` | `magma_scripts/verify_tier1_gf5.m` | `tier1_gf5.json` |
| **`GF(7)`** | **9** | 0 | +1 | `8..15` | `magma_scripts/verify_tier1_gf7.m` | `tier1_gf7.json` |
| **`GF(8)`** | **102** | 3 | +2 | `7..14` | `magma_scripts/verify_tier1_gf8.m` | `tier1_gf8.json` |
| **`GF(9)`** | **37** | 0 | +1 | `5..18` | `magma_scripts/verify_tier1_gf9.m` | `tier1_gf9.json` |
| **TOTAL** | **338** *(332 independent + 6 credited external-parent derivations)* | **17** | **+2** | — | `magma_scripts/verify_all_tier1.m` | `tier1_all_338.json` |

## Credits for External-Parent Derivations

Of the 338 Tier-1 Magma `PASS` codes, **332** are fully independent constructions and **6** are explicitly credited derivations from published parent matrices:
- **5 codes in `GF(4)`** (`[196,13,123]_4` extending `[195,13,122]_4`; `[192,14,118]_4`, `[193,14,119]_4`, `[194,14,120]_4` extending `[191,14,117]_4`; and `[191,13,120]_4` via 2-dual-word Construction Y1 hyperplane subcode of `[194,14,120]_4`): derived from **Ignacio Bolívar Centeno's** public matrices ([DOI 10.5281/zenodo.23989998](https://doi.org/10.5281/zenodo.23989998), commit `d1983b62`).
- **1 code in `GF(3)`** (`[190,12,109]_3`): 8-column Fourier extension of a public `codetables.de` construction (`BKLC.php?q=3&n=182&k=12`).

## How to Replay in Magma

```bash
# Verify one field at a time:
magma magma_scripts/verify_tier1_gf8.m
# Or verify all 338 Tier-1 codes in one run (local Magma installation):
cd magma_scripts && magma verify_all_tier1.m
```

## Why Higher-Dimension `GF(8)` / `GF(9)` Codes Are Kept in Separate Files

Our additional **914** improvements in `GF(8)` (`k = 13..59`) and `GF(9)` (`k = 12..32`) were proven locally by our custom exact bit-sliced AVX-512 and Blackwell CUDA Brouwer–Zimmermann / staircase provers, because they exceed the public Sydney Magma V2.30-1 online calculator's hard 120-second CPU runtime ceiling. They are submitted alongside Tier 1 in **strictly separate files** ([`../tier2_custom_verified/`](../tier2_custom_verified/README.md), including standalone local-Magma scripts `verify_tier2_gf8.m` and `verify_tier2_gf9.m`) so Tier 1 can be verified immediately while Tier 2 is audited separately on a local Magma installation.
