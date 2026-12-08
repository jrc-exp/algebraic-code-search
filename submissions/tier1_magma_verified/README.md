# Tier 1: 338 Linear Codes Checked in Magma V2.30-1 (`GF(2)`–`GF(9)`)

**Author:** Joseph Ryan Crawford (Independent Researcher, `joseph.r.crawford@gmail.com`)  
**Date:** 2026-12-08  
**How these were checked:** every code was run through **Magma V2.30-1** on the public University of Sydney online calculator (`Length(C)`, `Dimension(C)`, `Rank(M)`, `MinimumWeight(C)`, and `NumberOfWords(C, d)`). The results are recorded in `magma_certificates_tier1.json` and `data/magma_status.json`; those files are our record of the runs, and the `.m` scripts here repeat them.  
**Compared against:** every code is above the lower bound in our December 2026 snapshot of `codetables.de` and above the `457` cells of 2026 releases in `data/external_bounds_2026.json` (listed in [`docs/PRIOR_ART_AND_CREDITS.md`](../../docs/PRIOR_ART_AND_CREDITS.md)). The table changes and other releases may exist. None of these codes comes with a new theorem or a construction claimed as new; they are computer-found instances of known constructions.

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
| **TOTAL** | **338** *(332 from our own parent codes + 6 extending matrices published by others)* | **17** | **+2** | — | `magma_scripts/verify_all_tier1.m` | `tier1_all_338.json` |

## Credits for External-Parent Derivations

Of the 338 Tier-1 codes, **332** are built from parent codes found in this project and **6** extend a matrix published by someone else. Many of the 332 are a parent code punctured, shortened or extended, so the number of separate new codes is smaller than 332.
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

A further **914** records over `GF(8)` (`k = 13..59`) and `GF(9)` (`k = 12..32`) were checked only with programs written in this project, because they do not finish within the 120-second limit of the online Magma calculator. They have weaker evidence behind them, and an audit found labelling errors in 103 of them (see the Tier 2 README). They are kept in separate files ([`../tier2_custom_verified/`](../tier2_custom_verified/README.md), including standalone local-Magma scripts `verify_tier2_gf8.m` and `verify_tier2_gf9.m`) so Tier 1 can be verified immediately while Tier 2 is audited separately on a local Magma installation.
