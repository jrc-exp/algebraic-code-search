# Prior Art, Credits & What Is Ours

Lower bounds for linear codes are a cumulative effort of several decades. This page says whose ideas the work in this repository uses, what we compared our results against, and what we consider our own contribution.

---

## 1. What this repository contributes, and what it does not

**Ours:**

- Explicit generator matrices for `1,252` `(q, n, k)` cells where the stated minimum distance is above the lower bound in our snapshot of [`codetables.de`](http://www.codetables.de/BKLC/index.html) and above every 2026 release we tracked (Section 4). `338` are checked with Magma; `914` are checked only with our own programs.
- Search programs that apply known constructions (Section 3) at scale on one desktop machine.
- Programs that apply the staircase theorem of Section 2 to codes over `GF(8)` and `GF(9)` and to skew-cyclic and skew quasi-cyclic codes, using a search that fixes one coordinate at a time to zero or nonzero and shortens the code on each zero.

**Not ours:**

- **No new theorem.** The theorem that makes our distance proofs possible is Scott Duplichan's (Section 2).
- **No construction is claimed as new.** The families in [`TECHNIQUE_TO_RESULTS.md`](../TECHNIQUE_TO_RESULTS.md) are search programs built from standard ingredients: cyclic-type symmetry, trace codes, group orbits, Construction X, column extension (Section 3). The family names used in this repository ("Pauli–Gabor", "quadratic sections", "CRT weight table" and so on) are working names for those programs. We have not searched the literature family by family, so we do not know how close the precedents are for the less usual ones. The codes they produced are checked by Magma either way.
- **No claim of priority for the search method.** We did not find the coordinate-by-coordinate shortening search described in Duplichan's documents or in the other sources of Section 2. That is a statement about what we read, not a claim that it is new.

**Caveats on the counts:**

- A cell is not a new code. Many records are one parent code shortened, punctured or extended, which a table such as `codetables.de` derives by itself. In Tier 2, 322 of 914 records are a parent and 493 are derived from one (see the [Tier 2 README](../submissions/tier2_custom_verified/README.md)).
- "Above the table" means above our snapshot of December 2026. The table changes, and a cell page on `codetables.de` may also show an older, higher value from Brouwer's 2007 table. Four Tier-2 records are marked "NOT A FIRST" for that reason. We did not record that comparison for every cell.
- We compared against the releases listed in Section 4. Other releases may exist that we did not see.
- For 103 Tier-2 records the stored matrix is not the code the record describes; see [`LABEL_AUDIT.md`](../submissions/tier2_custom_verified/LABEL_AUDIT.md).

---

## 2. The distance proofs: whose theorem

Our Tier-2 provers ([`verifiers/skew_provers/`](../verifiers/skew_provers/), [`verifiers/cyclic_bz/`](../verifiers/cyclic_bz/)) rest on one statement, called the staircase in the source comments:

> In a code whose codeword supports are closed under rotation, every nonzero word of weight at most `F` has a rotation in which, for every `L`, the first `L` coordinates hold at most `floor(F*L/n)` nonzero symbols.

**This is Scott Duplichan's theorem.**

- S. Duplichan, *An Exact Minimum-Distance Algorithm for Binary Cyclic Codes*, 6 September 2026, revised November 2026. It proves the staircase on the information positions from the cycle lemma of Dvoretzky and Motzkin, and names it as the paper's main contribution.
- S. Duplichan, *cyclicSearch: Theory of Operation*, release 102, November 2026, **Theorem 2.2** ("Staircase over all coordinates"): the bound holds at every coordinate, the last coordinate of the rotated word is nonzero, and any larger weight ceiling may be used. This is the exact form our programs use.
- Both are in his Zenodo record [10.5281/zenodo.24792742](https://doi.org/10.5281/zenodo.24792742); the program is at `https://notabs.org/cyclicSearch/`. His results paper is [arXiv:2612.07889](https://arxiv.org/abs/2612.07889), *A Database of Binary Cyclic Codes for Constructions, and 666 Improved Binary Linear Codes* (4 December 2026).

Our cyclic and skew-cyclic proofs over `GF(8)` and `GF(9)` were written after his work and because of it. Earlier versions of this page said only that his campaign "inspired" ours, which understated the debt.

**Older results on the same line:**

| Source | What it has |
| :--- | :--- |
| C. L. Chen, PhD dissertation (1969) and *IEEE Trans. Inf. Theory* 16 (1970) 359–360; D. Coppersmith and G. Seroussi, *IEEE Trans. Inf. Theory* 30 (1984) 407–411 | For a cyclic code, some rotation of a word of weight `w` has at most `floor(k*w/n)` nonzeros in a window of `k` coordinates. This one-window bound is the classical starting point. We cite these from secondary sources and did not open the full texts. |
| J. F. Voloch, *Comput. Appl. Math.* 24(3), 2005 | The same bound over any `F_q`, with a table-lookup split of the enumeration. |
| Magma handbook; G. White (2005, and PhD thesis, Sydney, 2006) | Magma's minimum-weight algorithm uses a single information set for cyclic codes; White extends this to quasi-cyclic codes. We did not open White's texts. They are the likeliest place for an earlier quasi-cyclic version of what our index-`l` provers do. |
| A. E. Brouwer; K.-H. Zimmermann (1996); M. Grassl (2006) | Minimum-weight enumeration over several information sets, the method behind Magma's `MinimumWeight`. |
| I. Siap, T. Abualrub, N. Aydin, P. Seneviratne, *Int. J. Inf. Coding Theory* 2 (2011), Theorem 18 | A skew-cyclic code whose length is not coprime to the order of the automorphism is equivalent to a quasi-cyclic code. |

**What we added to it:**

1. *Use over `GF(8)` and `GF(9)` and for skew-cyclic codes.* The Frobenius map sends only zero to zero, so the twisted rotation still moves the support of a word by one place, and the theorem applies unchanged. This is a remark, not a theorem.
2. *A different search.* Duplichan enumerates messages on an information set and uses the rest of Theorem 2.2 as a lookup key. Our programs instead decide each coordinate in turn, zero or nonzero, shorten the code on each zero, and list the remaining subcode once its dimension is small. On our `GF(8)` codes this visits fewer words than a direct carry-over of his enumeration to `GF(8)` would by our estimate; on the binary codes of his paper his method is far better.
3. *A version for index `l`.* For one-generator quasi-cyclic and skew quasi-cyclic codes the programs apply the cycle lemma to groups of `l` coordinates (`stair9q.cpp`).

None of this has been written up or refereed.

---

## 3. Constructions and tools we use

| Source | Used for |
| :--- | :--- |
| **M. Grassl**, [`codetables.de`](http://www.codetables.de/BKLC/index.html) | The reference table of bounds for `GF(2)`–`GF(9)`. Our snapshots are in [`data/codetables/`](../data/codetables/). |
| **E. Z. Chen**, [Database of quasi-twisted codes](http://databases.cs.hkr.se/qtcodes/) | Generator polynomials of known quasi-cyclic and quasi-twisted codes; also one of the sources we compare against. |
| **R. Schürer & W. Ch. Schmid**, [MinT](http://mint.sbg.ac.at/table.php?i=c) | Cross-checks early in the campaign. |
| **W. Bosma, J. Cannon, C. Playoust**, Magma (University of Sydney) | All Tier-1 distance checks, through the public online calculator. |
| **O. Ore** (1933); **D. Boucher, W. Geiselmann, F. Ulmer**, *Skew-cyclic codes* (2007) | Skew polynomial rings and skew-cyclic codes. The observation that `x^m - 1` has many more factorisations in a skew polynomial ring, and so gives many more codes, is theirs. |
| **T. Abualrub, A. Ghrayeb, N. Aydin, I. Siap**, *On the construction of skew quasi-cyclic codes* (2010) | Skew quasi-cyclic codes, the family behind most of our `GF(8)` and `GF(9)` records. |
| **S. Ling & P. Solé**, *On the algebraic structure of quasi-cyclic codes I* (2001); **N. Aydin, I. Siap, D. K. Ray-Chaudhuri** (2001) | The decomposition of quasi-cyclic and one-generator quasi-twisted codes by the Chinese remainder theorem, which our "CRT weight table" search implements. |
| **N. J. A. Sloane, S. M. Reddy, C.-L. Chen** (1972) | Construction X. |
| **W. O. Alltop** (1984) | Construction XX. |
| **F. J. MacWilliams & N. J. A. Sloane**, *The Theory of Error-Correcting Codes* (1977) | Shortening, puncturing, Construction Y1 and the other standard modifications. |
| **A. Kohnert** (2007), `arXiv:cs/0701112` | Extending a code by columns chosen from its minimum-weight words; the idea behind `engines/lifting/uplift_scan.py` and `chain_lift.py`. |
| **C. Carlet, C. Ding, J. Yuan** (2005) | Linear codes from perfect nonlinear (planar) functions, the family behind three `GF(3)` records. |
| **R. Akre et al.** (2021), `arXiv:2108.06752`; **Z. Yu et al.** (2024, 2026), `arXiv:2412.15551`, `arXiv:2608.18664` | Codes from ideals of abelian group algebras with Construction X; the model for `engines/group_algebras/`. |
| **Y. Li, S. Li, Z. Sun** (2026), `arXiv:2612.07669` | Binary codes from the dual of the Melas code, with distance bounds proved from Kloosterman sums. Some of our binary records (the "inversion map" ones) are described in their `provenance` as built on the dual of the Melas code. We have not compared the two constructions in detail; theirs has proofs and ours has only computer checks, so theirs is the reference for this family. |

Some of the older entries are cited from memory of the standard literature and were not re-read for this page.

---

## 4. 2026 releases we compared against

The registry [`data/external_bounds_2026.json`](../data/external_bounds_2026.json) holds `457` cells, after propagation to neighbouring cells, from the releases below. A cell of ours is dropped from the totals when a release in the registry already has the same or a better distance: `72` cells were dropped this way. We make no claim about who found a dropped cell first or how.

| Researcher / Team | Date (2026) | Fields | Our cells dropped | Notes | Reference |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Z. Yu et al.** | Aug 19 | `GF(3)`, `GF(4)` | 0 | Abelian group-algebra ideals with Construction X. | [arXiv:2608.18664](https://arxiv.org/abs/2608.18664) |
| **A. Seddas, V. Shashkov, M. Viazovska, E. Abbe** (`LinCodeEvolve`) | Sep 29 | `GF(2)` | 0 | LLM-guided search for binary codes. | [arXiv:2609.37056](https://arxiv.org/abs/2609.37056) |
| **Vidit Patankar** (`vidigoat`) | Oct 15–16 | `GF(5)` | **3** | Seven `GF(5)` records. | [GitHub](https://github.com/vidigoat/optimization-records/commit/5829b492) |
| **Arhan Canlı** (`Quantavane`) | Oct 24–Nov 10 | `GF(3)`–`GF(9)` | 0 | Registry of quasi-twisted and quasi-cyclic codes. | [GitHub](https://github.com/arhancanli/quantavane-records) |
| **Ignacio Bolívar Centeno** | Nov 5 | `GF(4)` | **11** | 13 nested quasi-cyclic + Construction X matrices. **Five of our Tier-1 `GF(4)` records are built on his matrices** (`[196,13,123]_4`, `[192,14,118]_4`, `[193,14,119]_4`, `[194,14,120]_4`, `[191,13,120]_4`, from his `[195,13,122]_4` and `[191,14,117]_4`, commit `d1983b62`). | [Zenodo 23989998](https://doi.org/10.5281/zenodo.23989998) · [GitHub](https://github.com/IgnacioBolivarCenteno/linear-code-records) |
| **Ricardo Pinho** | Nov 6–8 | `GF(5)`, `GF(9)` | 0 | `GF(5)` and `GF(9)` certificates. | [GitHub](https://github.com/rpinho/math-certificates) |
| **Sebastian Cochinescu** | Nov 10–12 | `GF(7)`–`GF(9)` | **3** | Quasi-cyclic codes and Construction X; 3 of our `GF(7)` cells dropped. | [arXiv:2611.14433](https://arxiv.org/abs/2611.14433) · [GitHub](https://github.com/cochinescu/linear-code-records) |
| **Anuj Kumar** | Nov 16 | `GF(2)` | 0 * | Five binary matrices. | [generalised.si](https://generalised.si/research/candidate-binary-codes) |
| **Truth Mines** (`usize`) | Nov 17 | `GF(2)`–`GF(9)` | 0 * | Block-weight tables and block-wise annealing. | [GitHub](https://github.com/usize/truth-mines/blob/main/linear-codes/NOTES.md) |
| **Thomas Abirached** | Nov 21 | `GF(2)` | **13** | 14 binary matrices. | [GitHub](https://github.com/thomasabirached1/codetables-records-2026) |
| **Loop Studio** | Nov 27–28 | `GF(5)`, `GF(7)`, `GF(8)` | 0 | 12 cells from one-generator QC/QT codes. | [GitHub](https://github.com/loopstudioapp/science) |
| **Scott Duplichan** | Sep 6 (algorithm) / Dec 4 (results) | `GF(2)` | 0 * | 666 binary codes of dimension 36 to 147. Our binary records have dimension 17 to 26, so they cannot coincide. **The staircase theorem behind our Tier-2 proofs is his** (Section 2). | [arXiv:2612.07889](https://arxiv.org/abs/2612.07889) · [Zenodo 24792742](https://doi.org/10.5281/zenodo.24792742) |
| **Yang Li, Shitao Li, Zhonghua Sun** | Dec 4 | `GF(2)` | **33** | *Record-Breaking Binary Codes From Kloosterman Sums*: two explicit families from the dual of the Melas code, with proved distance bounds; the abstract reports gains of 4 in five cases. 33 of our binary cells dropped. See also Section 3. | [arXiv:2612.07669](https://arxiv.org/abs/2612.07669) |
| **Hugo Polloli** | Dec 6 | `GF(9)` | 0 | A quasi-twisted code and two punctured codes. | [GitHub](https://github.com/Hugo-Polloli/codetables-records-2026) |
| **Shlok Bendkule** | Dec 4 | `GF(5)` | 0 | A generator and a punctured code. | [GitHub](https://github.com/l4rp7/formal-conjectures-proofs) |
| **S. Gbedozin** | Dec 5 | `GF(7)` | 0 | Two inequivalent `[59,9,39]_7` codes. | [Zenodo 24876648](https://doi.org/10.5281/zenodo.24876648) |
| **`nondoli11/classical-code-records`** | Dec 8 | `GF(8)`, `GF(9)` | **9** | 239 cells pushed on Dec 8; 4 `GF(8)` and 5 `GF(9)` Tier-2 cells of ours dropped. | [GitHub](https://github.com/nondoli11/classical-code-records) |
| **Total dropped** | — | — | **72** | Not counted anywhere in this repository. | [`data/external_bounds_2026.json`](../data/external_bounds_2026.json) |

\* The registry file contains no cells from this release, so `verifiers/verify_submissions.py` does not check against it. For Duplichan the dimension ranges do not meet. For Kumar and Truth Mines the "0" is from a check made during the campaign that the files here do not reproduce.

Earlier versions of this page gave three names wrongly: Sebastian Cochinescu was listed as "Radu", Amal Seddas as "M. Seddas", and Yang Li, Shitao Li and Zhonghua Sun as "C. Li, R. Li & H. Sun".

---

## 5. Authorship, hardware and use of AI

- **Author:** Joseph Ryan Crawford, Independent Researcher (`joseph.r.crawford@gmail.com`).
- **Hardware:** one desktop machine, AMD Ryzen 7 9800X3D (8 cores, AVX-512, 31.6 GB RAM) and NVIDIA GeForce RTX 5070 Ti (16 GB).
- **Use of AI:** the search programs, the provers and most of the text in this repository were written by AI models (Google Gemini, Anthropic Claude, OpenAI Codex) working under the author's direction, and many record files name the model that produced a result. The audit of 8 December 2026 that led to this page's corrections was also done with an AI model. Tier-1 distances are checked by Magma V2.30-1. Tier-2 distances are checked only by programs written in this project.
