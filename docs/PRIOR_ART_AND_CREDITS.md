# Prior Art, Credits & 2026 Community Audit

Linear code lower bounds are a cumulative, forty-year community effort. Every improvement reported in this repository is measured against both live [`codetables.de`](http://www.codetables.de/BKLC/index.html) tables and **`14` contemporary 2026 arXiv, GitHub, and Zenodo releases** tracked in [`data/external_bounds_2026.json`](../data/external_bounds_2026.json) (`457` propagated external cells as of December 8, 2026).

Across **`1,324`** locally discovered table-beating cells, **`72`** independently rediscovered cells that tie or fall below an earlier 2026 community release are **explicitly excluded and credited**, leaving **`1,252` strictly unique improvements** (`338` Tier-1 Magma `PASS` + `914` Tier-2 custom-prover verified).

---

## 1. Foundational Benchmarks & Databases

- **Markus Grassl — [`codetables.de`](http://www.codetables.de/BKLC/index.html):** Authoritative public reference for best-known linear codes over `GF(2)`, `GF(3)`, `GF(4)`, `GF(5)`, `GF(7)`, `GF(8)`, and `GF(9)`. Snapshots archived in [`data/codetables/`](../data/codetables/).
- **Eric Z. Chen — [Database of Quasi-Twisted / Quasi-Cyclic Codes](http://databases.cs.hkr.se/qtcodes/):** Curated QT/QC generator polynomials across finite fields.
- **Rudolf Schürer & Wolfgang Ch. Schmid — [MinT (`mint.sbg.ac.at`)](http://mint.sbg.ac.at/table.php?i=c):** Cross-checked during early campaign phases.

## 2. Foundational Constructions & Algorithms

- **O. Ore (1933) / D. Boucher, W. Geiselmann, F. Ulmer (2007)** — Skew polynomial rings $\mathbb{F}_q[x; \theta]$ and skew-cyclic codes.
- **N. J. A. Sloane (1972)** — Construction X ($C_1 \supset C_2$ with auxiliary tail code on the quotient).
- **W. O. Alltop (1984)** — Construction XX (two nested subcodes $C_2, C_3 \subset C_1$ and their intersection $C_2 \cap C_3$).
- **A. E. Brouwer & K.-H. Zimmermann** — Exact minimum-weight enumeration via disjoint/overlapping information sets (underlying Magma's `MinimumWeight` and our custom exact provers).
- **Axel Kohnert (2007)** — Minimum-weight codeword extension (`arXiv:cs/0701112`), inspiring `engines/lifting/uplift_scan.py` and `chain_lift.py`.
- **R. Akre et al. (2021)** (`arXiv:2108.06752`) & **Z. Yu et al. (2024, 2026)** (`arXiv:2412.15551`, `arXiv:2608.18664`) — Group-algebra / abelian codes $\mathbb{F}_q[C_a \times C_b]$ and Construction X over `GF(2)`, `GF(3)`, and `GF(4)`.

## 3. Contemporary 2026 Releases Audited (`data/external_bounds_2026.json`)

The autumn/winter 2026 coding-theory "gold rush" saw rapid parallel discoveries across arXiv, GitHub, and Zenodo. Every cell in our `1,251`-record release strictly exceeds the union of `codetables.de` and all tracked 2026 releases below, with all `72` overlapping cells transparently excluded:

| Researcher / Team | Date (2026) | Fields | Local Overlaps Excluded | Notes & Attribution | Reference |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Z. Yu et al.** | Aug 19 | `GF(3)`, `GF(4)` | 0 | Abelian group-algebra ideals + Construction X; inspired `engines/group_algebras/abelian_probe.py`. | [arXiv:2608.18664](https://arxiv.org/abs/2608.18664) |
| **M. Seddas et al. (`LinCodeEvolve`)** | Sep 29 | `GF(2)` | 0 | Evolutionary/LLM-assisted binary constructions raising 22 cells. | [arXiv:2609.37056](https://arxiv.org/abs/2609.37056) |
| **Vidit Patankar (`vidigoat`)** | Oct 15–16 | `GF(5)` | **3** | Seven `GF(5)` linear code records; 3 local overlaps excluded. | [GitHub](https://github.com/vidigoat/optimization-records/commit/5829b492) |
| **Arhan Canlı (`Quantavane`)** | Oct 24–Nov 10 | `GF(3)`–`GF(9)` | 0 | Broad cross-field QT/QC registry. | [GitHub](https://github.com/arhancanli/quantavane-records) |
| **Ignacio Bolívar Centeno** | Nov 5 | `GF(4)` | **11** | 13 factor-defined nested QC + Construction X matrices. **Direct parent credit:** 5 Tier-1 `GF(4)` records (`[196,13,123]_4`, `[192,14,118]_4`, `[193,14,119]_4`, `[194,14,120]_4`, and its Construction Y1 subcode `[191,13,120]_4`) explicitly derive from his `[195,13,122]_4` and `[191,14,117]_4` matrices (`commit d1983b62`). | [Zenodo 23989998](https://doi.org/10.5281/zenodo.23989998) · [GitHub](https://github.com/IgnacioBolivarCenteno/linear-code-records) |
| **Ricardo Pinho** | Nov 6–8 | `GF(5)`, `GF(9)` | 0 | `GF(5)` and `GF(9)` code certificates. | [GitHub](https://github.com/rpinho/math-certificates) |
| **Radu Cochinescu** | Nov 10–12 | `GF(7)`–`GF(9)` | **3** | `GF(7)`, `GF(8)`, `GF(9)` records; 3 local `GF(7)` overlaps excluded. | [arXiv:2611.14433](https://arxiv.org/abs/2611.14433) · [GitHub](https://github.com/cochinescu/linear-code-records) |
| **Anuj Kumar** | Nov 16 | `GF(2)` | 0 | Five binary linear code matrices. | [generalised.si](https://generalised.si/research/candidate-binary-codes) |
| **Truth Mines (`usize`)** | Nov 17 | `GF(2)`–`GF(9)` | 0 | Precomputed block-weight tables, orbit grouping, and block-wise SA (`qt.c`). | [GitHub](https://github.com/usize/truth-mines/blob/main/linear-codes/NOTES.md) |
| **Thomas Abirached** | Nov 21 | `GF(2)` | **13** | 14 classical binary matrices; 13 local overlaps excluded. | [GitHub](https://github.com/thomasabirached1/codetables-records-2026) |
| **Loop Studio** | Nov 27–28 | `GF(5)`, `GF(7)`, `GF(8)` | 0 | 12 cells via 1-generator QC/QT + 1- and 2-dimensional augmentations. | [GitHub](https://github.com/loopstudioapp/science) |
| **Scott Duplichan** | Nov 29 / Dec 4 | `GF(2)` | 0 | 666 binary improvements (`arXiv:2612.07889`, Zenodo `24792742`); directly inspired our cyclic-prefix BZ + Construction X/XX pipeline over `GF(8)`/`GF(9)`. Verified `0` overlaps with our binary set. | [arXiv:2612.07889](https://arxiv.org/abs/2612.07889) · [Zenodo 24792742](https://doi.org/10.5281/zenodo.24792742) |
| **C. Li, R. Li & H. Sun** | Dec 4 | `GF(2)` | **33** | Binary linear code improvements including four `+4` cells (`[208..211,19,88]_2`); all 33 overlapping local binary discoveries excluded. | [arXiv:2612.07669](https://arxiv.org/abs/2612.07669) |
| **S. Gbedozin** | Dec 5 | `GF(7)` | 0 | Two inequivalent `[59, 9, 39]_7` codes. | [Zenodo 24876648](https://doi.org/10.5281/zenodo.24876648) |
| **`nondoli11/classical-code-records`** | Dec 8 | `GF(8)`, `GF(9)` | **9** | 239 high-rate cells pushed Dec 8, 2026; 4 `GF(8)` and 5 `GF(9)` Tier-2 ties excluded (`0` Tier-1 overlaps). | [GitHub](https://github.com/nondoli11/classical-code-records) |
| **TOTAL EXCLUDED OVERLAPS** | — | — | **72** | Transparently credited and removed from all claimed totals. | [`data/external_bounds_2026.json`](../data/external_bounds_2026.json) |

---

## 4. Authorship, Hardware & AI Collaboration Disclosure

- **Author:** **Joseph Ryan Crawford**, Independent Researcher (`joseph.r.crawford@gmail.com`).
- **Compute Hardware:** Single local desktop workstation — **AMD Ryzen 7 9800X3D** (8c/16t, 96 MB 3D V-Cache, AVX-512, 31.6 GB RAM) + **NVIDIA GeForce RTX 5070 Ti** (16 GB GDDR7, Blackwell `sm_120`).
- **AI Collaboration:** Conducted under human mathematical direction in collaboration with frontier AI models (**Google Gemini**, **Anthropic Claude**, and **OpenAI Codex**) for cross-domain algebraic synthesis, Rust/AVX-512/CUDA kernel engineering, independent zero-shared-code exact C++/Rust provers, and prior-art auditing. Every Tier-1 record is independently certified by official **Magma V2.30-1** (`MinimumWeight` + `NumberOfWords`), and every Tier-2 record includes complete generator matrices and open verifier source.
