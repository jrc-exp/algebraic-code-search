# Distance programs for codes with a rotation symmetry

Each program tests one statement about one code: "no nonzero word has weight at most `F`". It first checks that the rows have full rank and that the code is closed under the rotation it is told about, and stops if not.

All of them use the staircase bound of Scott Duplichan (2026): a word of weight at most `F` in a code whose supports are closed under rotation has a rotation in which every prefix of length `L` holds at most `floor(F*L/n)` nonzero symbols. See [`docs/PRIOR_ART_AND_CREDITS.md`](../../docs/PRIOR_ART_AND_CREDITS.md). Because they share that argument, two of these programs agreeing guards against a programming error, not against an error in the argument.

| Program | Field | Codes | Notes |
| :--- | :--- | :--- | :--- |
| `stair8.cpp` | `GF(8)` | cyclic, skew-cyclic | C++, bit-sliced, walks the coordinates from the left |
| `stair8q.cpp` | `GF(8)` | the same, and rotation by `index` places (skew quasi-cyclic, blocks interleaved) | `stair8` with an index; equal to it for index 1 |
| `skew_verify2.rs`, `skew_verify2q.rs` | `GF(8)` | as above | Rust, one byte per symbol, walks from the right; written separately from `stair8` |
| `stair9q.cpp` | `GF(9)` | rotation by `index` places, wrap constant 1 or 2 (= -1) | C++ |
| `skew_verify9.rs`, `skew_verify9q.rs` | `GF(9)` | as above | Rust, from the right |
| `fable_rows_check_gf9.cpp`, `fable_rows_check_gf9_idx.cpp`, `fable_rows_check_gf9_b.cpp` | `GF(9)` | skew-cyclic codes given by rows | the first two walk positions; `_b` lists messages on an information set |
| `skew_gpu_prover.rs`, `skew_gpu_prover_k64.rs`, `skew_gpu_prover_gf9.rs` | `GF(8)`, `GF(9)` | skew-cyclic, index 1 | the same search on a GPU (CUDA); the one program behind nearly all Tier 2B records |

The `checked_by` field of a Tier-2 record names the programs that were run on its parent code.

## Build

```bash
g++ -O3 -march=native -std=c++17 -pthread -static stair8q.cpp -o stair8q
g++ -O3 -march=native -std=c++17 -pthread -static stair9q.cpp -o stair9q
rustc -O -C target-cpu=native skew_verify2q.rs
rustc -O -C target-cpu=native skew_verify9q.rs
```

## Run

The input is a text file with `k` lines of `n` digits (the `rows` of a record).

```bash
stair8q       rows.txt F threads [T=3] [splitdepth=20] [twist=1] [index=1]
skew_verify2q rows.txt F threads [T=3] [split=22] [twist=1] [sample=0] [index=1]
stair9q       rows.txt F threads [T=3] [splitdepth=20] [twist=1] [index=1] [lam=1]
skew_verify9q rows.txt F threads [T=3] [split=22] [twist=1] [sample=0] [index=1] [lam=1]
```

`twist=0` is a plain rotation, `twist=1` a rotation followed by the Frobenius map. To prove `d >= D`, run with `F = D-1`. A successful run ends with `RESULT: no nonzero word of weight <= F` or `PROVED: ...`.

[`../recheck_parents.py`](../recheck_parents.py) does this for the parent codes stored in the Tier-2 files, taking the rotation from each record's `basis`.
