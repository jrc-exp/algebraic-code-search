# Distance check by parity-check columns (OpenCL)

A code has a word of weight at most `w` exactly when some `w` columns of a parity-check matrix are linearly dependent. `prove.py` builds a parity-check matrix on the CPU and `support.cl` tests every set of `d-1` columns on a GPU. A complete search with no dependent set proves `d >=` the stated value.

This does not use the staircase bound and shares no code with the programs in `../skew_provers/`. It is practical only for small `d`. It is the second program behind three Tier-2 records, `[43,30,9]_8`, `[44,31,9]_8` and `[45,32,9]_8`; the receipts of those runs are `gf8_43_30_9.json`, `gf8_44_31_9.json` and `gf8_45_32_9.json`, and the `matrix_sha256` in each receipt is the one of the stored record.

`controls.py` runs the program on small codes with known distance, including codes with a false claimed distance (`false_distance_controls.json`).

```bash
pip install pyopencl numpy
python prove.py ../../submissions/tier2_custom_verified/tier2_gf8_777.json --n 45 --k 32 --d 9 --limit 200000000
```
