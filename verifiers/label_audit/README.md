# Checks of the records against their descriptions

These scripts test the record files in `submissions/`. None of them computes a minimum distance.
They need Python 3 with NumPy; run them from the repository root.

```bash
python verifiers/label_audit/check_basis.py .          # every Tier-2 record against its 'basis'
python verifiers/label_audit/check_tier1_labels.py .   # Tier-1 labels that state a testable structure
```

## `check_basis.py`

Every Tier-2 record has a `basis` entry that says how its matrix is built. There are four kinds.

| `type` | Meaning | What the script tests |
| :--- | :--- | :--- |
| `symmetric` | The code is closed under rotation by `step` places, with the Frobenius map applied `frobenius_power` times and the constant `wrap` on the places that wrap around. | The closure, on the stored rows. |
| `construction_x` | After removing `tail` columns, the words with a zero tail form a symmetric code (`inner`) and all words form a second symmetric code (`outer`). | Both closures and the inner dimension. |
| `derived` | A record of the same file (or of Tier 1), shortened on the coordinates `shorten`, with the coordinates `delete` removed and `append` zero columns added. | That this recipe applied to the parent's stored matrix gives the same code, and that the stated `d` is what the recipe allows. |
| `edge` | A subcode, shortening, puncturing or extension of another record of the same file. | The same, for that rule. |

It also tests that every chain of `derived` and `edge` records ends at a `symmetric` or `construction_x` record or in Tier 1, that the two-program flag of a record equals the flag of the record its chain ends at, and that every stored `attaining_word` is a codeword of weight `d`.

A pass means each matrix is what its record says. It says nothing about whether the lower bound of a parent code is right; that is what the provers in `verifiers/skew_provers/` and `verifiers/cyclic_bz/` are for.

## `check_tier1_labels.py`

Tier-1 distances were computed by Magma on the stored matrices, whatever the labels say. This script tests the labels that a program can read: quasi-cyclic and quasi-twisted codes given with block length, index and wrap constant (28 records), and puncturings of a named record (8 records). The other Tier-1 labels are free text.

## `isd_sweep.py` and `add_words.py`

`isd_sweep.py` runs a Lee–Brickell search on every Tier-2 matrix. A codeword lighter than `d` would disprove a record; the search of December 8, 2026 found none in the 914 matrices. A codeword of weight exactly `d` shows that `d` is the exact distance if the lower bound holds. `add_words.py` checks such words and stores them in `attaining_word`. Finding no lighter word proves nothing.

```bash
python verifiers/label_audit/isd_sweep.py . OUT/isd.json 6 40 300
python verifiers/label_audit/add_words.py . plan OUT/isd.json
```

`audit_labels.py` holds the field arithmetic the other scripts use.
