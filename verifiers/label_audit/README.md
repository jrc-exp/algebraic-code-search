# Tier-2 label audit scripts

These scripts check whether each generator matrix in `submissions/tier2_custom_verified/` is the code its `provenance` text describes. The findings are written up in [`submissions/tier2_custom_verified/LABEL_AUDIT.md`](../../submissions/tier2_custom_verified/LABEL_AUDIT.md).

They need Python 3 with NumPy. Run them from the repository root; `.` below is the repository root and `OUT` is any scratch folder.

```bash
python verifiers/label_audit/audit_labels.py .                         # strict tests, prints the counts
python verifiers/label_audit/audit_labels2.py . OUT/derived.json       # looser reading of the recipes
python verifiers/label_audit/audit_xshape.py .                         # Construction X shape test, GF(8)
python verifiers/label_audit/gf9_qc_probe.py .                         # the three GF(9) records with a sign
python verifiers/label_audit/mismatch_justify.py . OUT/derived.json OUT/justified.json
python verifiers/label_audit/build_label_audit.py . OUT/justified.json submissions/tier2_custom_verified/label_audit.json
python verifiers/label_audit/unresolved_parents.py . 79,38,24 78,37,24 83,25,38 82,25,37
```

The whole sequence takes a few minutes. `build_label_audit.py` writes the same `label_audit.json` that is in the repository.

## The direct proof of `[78,24,36]_8`

```bash
python verifiers/label_audit/x78_components.py . OUT        # writes OUT/c73_21.txt and OUT/c73_24.txt
g++ -O3 -march=native -std=c++17 -static -pthread -o stair8 verifiers/skew_provers/stair8.cpp
./stair8 OUT/c73_21.txt 35 8 3 20 0     # no nonzero word of weight <= 35
./stair8 OUT/c73_24.txt 32 8 3 20 0     # no nonzero word of weight <= 32
```

The last argument `0` selects plain cyclic rotation. Each run prints `RESULT: no nonzero word of weight <= F, so d >= F+1` when it succeeds.

## The lighter-word search

```bash
python verifiers/label_audit/isd8_targets.py . 60000 11 83,25,38 82,25,37 79,38,24 78,37,24
```

This is a Lee-Brickell search on the stored matrix and on a random code of the same size. It can find a word lighter than the claimed distance. When it finds none, that proves nothing.

## What the scripts do not do

They do not run any distance proof again, and they do not test the records whose description they cannot parse. The counts of untested records are in `LABEL_AUDIT.md`.
