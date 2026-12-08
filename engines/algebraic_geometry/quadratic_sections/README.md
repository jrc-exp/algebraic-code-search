# Binary codes from deleting a multiplicative coset

Two inequivalent binary **[204,20,82]** codes improve the lower bound of 80 listed by Grassl and MinT on December 6, 2026. Every nonzero message was enumerated in a separate Python reconstruction. The two codes have different numbers of minimum-weight words, 2,040 and 2,244. One parent parameter cell and six elementary descendants improve the comparison bounds below. Historical priority is open. [Grassl](https://www.codetables.de/BKLC/BKLC.php?q=2&n=204&k=20) · [MinT](http://mint.sbg.ac.at/query.php?i=c&de=1&b=2&s=204&n=20) · [All comparisons](comparison.json) · [Matrices and weight distributions](matrices.json)

| Length | Dimension | Previous lower bound | Exact distance | Construction from the first parent |
|---:|---:|---:|---:|---|
| 202 | 19 | 80 | 81 | Shorten once and puncture once |
| 203 | 19 | 81 | 82 | Shorten once |
| 203 | 20 | 80 | 81 | Puncture once |
| 204 | 20 | 80 | 82 | Parent |
| 205 | 20 | 80 | 82 | Repeat the first column once |
| 206 | 20 | 80 | 82 | Repeat the first column twice |
| 207 | 20 | 81 | 82 | Repeat the first column three times |

The comparison takes the largest of the live Grassl and MinT lower bounds, the elementary consequences of 2,639 listings in Chen's binary quasi-twisted directory, and corresponding bounds from the repo's Grassl snapshot, expanded external floors, and binary record files. The propagation includes shortening, puncturing, padding and binary parity extension. The generator matrices listed for these seven cells all have full support. [Comparison script and inputs](compare.py) · [Chen's directory](http://databases.cs.hkr.se/qtcodes/searchqc2.php?q=2&n=&k=&p=&m=&author=)

## Construction

Take a primitive element g of GF(256) with polynomial 0x11d. Delete 0 and the 51 elements whose discrete logarithm to base g is 4 modulo 5. Equivalently the three deleted norm circles have log residues 4, 9 and 14 modulo 15. On the remaining 204 points evaluate

    Tr_8(u x + a x^e) + Tr_4(c x^17)

where u and a range over GF(256), c ranges over its GF(16) subfield, and the traces land in GF(2). Take e = 3 for the first parent and e = 9 for the second. Row order uses the polynomial basis for the two GF(256) coefficients and the first four powers of g^17 for c. Column order uses increasing polynomial-basis integer encoding of x. Each nonzero linear functional of the message defines a possible appended column. Solving the binary equations imposed by all minimum words shows that neither parent admits a one-column extension to distance 83. [Independent reconstruction and extension test](audit.py)

## Search coverage

The full-cube starting point was [256,21,112]. The 12-dimensional space of polar forms for e = 9 and the norm term has 2,635 nonzero forms of rank six and 1,460 of rank eight. A binary additive space of alternating forms on eight variables with minimum rank six has dimension at most 12. This motivated changing the evaluation points. [Rank bound, Theorem 1.2](https://arxiv.org/html/2611.22622v1)

* **Subfield lines and norm circles.** The search used all unions of cosets of the subgroups of orders 15 and 17 in GF(256)*, with optional origin and length at least 128. The functions had all eight linear coefficients, zero to two full trace terms from exponents 3, 5 and 9, and an optional norm term and constant. At least one nonlinear term was required. Rotation and Frobenius reduced 4,259,840 labelled choices to 42,848 cases covering 31 lengths. Most rejections required a single low-weight message. Python checked every rejection witness. For survivors the native program exhausted representatives using multiplicative symmetry, and Python enumerated every message without using that symmetry. Including the origin adds a zero column to the two successful recipes. [Run data](results.json)
* **Displaced circles.** Keeping two deleted circles fixed and translating the third by every nonzero additive shift gave 765 distinct domains per parent at lengths 205, 206 and 208. None improved the incumbent at its length. [Results](two_centers.json)
* **Higher-degree monomials.** On the successful domain, keep Tr_8(u x) and vary the other two trace exponents over all distinct Frobenius orbits of sizes eight and four, excluding the already present linear orbit. Of the 87 pairs, exactly (3,17) and (9,17) reached 82. [Matrices and witnesses](trace_powers.json)
* **Coupled Walsh spectra.** A separate search joined two 128-point evaluations of Tr_7(a x^3 + b x^5) with a shared linear term and constant. On the second sheet it applied a common Frobenius power and independent nonzero scalings to a and b, optionally added a, b or their sum to the linear coefficient, and allowed any linear function of (a,b) as the relative constant. For target [256,22,105], each message constrains the allowed sign of its second Walsh coefficient. Across 451,612 templates, 451,597 admitted a message coefficient pair for which both signs failed. The remaining 15 produced inconsistent binary sign equations. This excludes every one of the 16,384 linear sign choices per template. The raw output columns give the Frobenius index, offset choice, both-sign failures, inconsistent systems and survivors. [Counts](stitched.txt) · [Search and direct Walsh checks](stitched.cpp)

## Replay on the 9800X3D

From the repository root in PowerShell, the following uses the standard Python library and GCC with OpenMP. The search uses AVX-512 VPOPCNTDQ and VL on a 256-bit truth table. The Windows executables consult the processor topology to pin one worker to each of two physical cores. The first command restricts the surrounding Python drivers and compiler to the same two logical processors on the experiment host.

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$p = 'experiments/quadratic_sections'
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/search.cpp" -o "$p/search.exe"
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/stitched.cpp" -o "$p/stitched.exe"
python "$p/run.py" --solver "$p/search.exe"
python "$p/audit.py"
python "$p/two_centers.py"
python "$p/trace_powers.py" --solver "$p/search.exe"
& "$p/stitched.exe" | Set-Content -Encoding ascii "$p/stitched.txt"
python "$p/compare.py"
```

The final command refreshes live external bounds. Earlier commands use only local inputs. The primary scan records hashes of its floor inputs and its ordered witness stream.

## Short extensions from minimum-weight messages

The first parent yields two additional binary parameter cells. Both Python and the repository's standalone C enumerator checked all 1,048,576 messages for each matrix. Together with the seven cells above this brings the binary experiment to nine distinct cells above the checked bounds. [Matrices, spectra and C verification](extensions.json) · [Public and local comparison](extension_comparison.json)

| Length | Dimension | Previous lower bound | Exact distance | Words of minimum weight |
|---:|---:|---:|---:|---:|
| 209 | 20 | 82 | 83 | 294 |
| 210 | 20 | 83 | 84 | 1,167 |

For exponent 3, project each of the 2,040 minimum-weight messages onto its eight-bit coefficient a. The binary span of 2, 9 and 165 avoids every one of these projections. Append the five bits of a modulo this subspace, using parity masks 13, 16, 36, 64 and 132 on a. Every weight-82 word gains at least one bit. All other nonzero words already have weight at least 84. An overall parity bit then raises distance 83 to 84. The search for a disjoint kernel is an instance of the critical-exponent problem for a set of binary vectors. [Background on critical exponents](https://www.kurims.kyoto-u.ac.jp/~kyodo/kokyuroku/contents/pdf/1889-02.pdf)

The AVX-512 kernel solver enumerates binary subspaces by unique reduced echelon bases and checks each new coset against the forbidden projections. A five-bit control compared its answers to independent brute force on 31 small inputs. On both parents it also searched for a four-bit suffix built from (u,c) or (a + t u^(2^f),c), for all t in GF(256) and 0 ≤ f < 8 up to multiplication by g^5 on evaluation points. No four-bit map in these families covered every minimum-weight message.

For swaps among the 255 nonzero field points, every retained point covers 820 minimum words of the first parent and each omitted point covers 1,200. A swap can therefore increase their total weight by only 380, while raising the distance requires a gain of at least 2,040. The analogous counts for the second parent are 902, 1,320 and 2,244. These inequalities exclude one through five swaps. To check six, fix one added point using the cyclic symmetry of the omitted coset. For each parent the search tested all 2,118,760 anchored six-point subsets. Whenever all minimum words gained a bit, every retained point hit some word that had gained exactly one. Even a single removal would then leave a word of weight at most 82. This rules out six swaps for both parents. [Swap census](swaps.json)

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$p = 'experiments/quadratic_sections'
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/kernel.cpp" -o "$p/kernel.exe"
gcc -O3 -march=native independent_verify.c -o "$p/independent_verify.exe"
python "$p/extend.py" --solver "$p/kernel.exe" --checker "$p/independent_verify.exe"
python "$p/swaps.py"
python "$p/compare.py" --extensions
```

## Four arbitrary appended coordinates

The exact minima for the number of uncovered weight-82 messages are **24 of 2,040** for exponent 3 and **6 of 2,244** for exponent 9. Consequently neither parent extends to [208,20,83] by appending four binary linear forms, even with all 20 message bits available. [Optima and attaining columns](fourier_tail_24.json)

Let F(v) be the sum of (-1)^(m·v) over minimum-weight messages m. For any four-dimensional check space H, orthogonality of characters gives its uncovered count as the sum of F over H divided by 16. When a partial check space S is fixed, the rest of H consists of 16/|S| − 1 cosets of S. At least one has sum no greater than their average. For a target count t this average is at most (16t − sum over S)/(16/|S| − 1). Branch on every coset that meets this inequality, using the element with least (F(v),v) as its representative. A check matrix of rank below four can always be extended to rank four without increasing the number missed. This covers arbitrary four-column tails. Dynamic tightening finds the exact minimum whenever the initial threshold is attained or bettered.

The first check was reduced by two coordinate symmetries, multiplication by g^5 and x ↦ g x². The executable validates invertibility and preservation of the entire minimum-message set before applying either symmetry. Small six-bit instances were checked independently by enumerating every two-dimensional kernel. Each attaining witness was re-evaluated directly against all minimum messages. [Zero threshold](fourier_tail_0.json) · [Intermediate threshold](fourier_tail_12.json)

For each of the two displayed optimal four-check spaces, a second search deleted each original coordinate in turn, adjoined an arbitrary fifth check, and allowed every basis of the resulting five-bit suffix. A minimum message losing its old bit must avoid zero and every new unit syndrome. All minimum messages must avoid zero. Binary equations on the fifth check implement these conditions exactly. Neither of these two spaces gave a successful repair at any of the 204 deletion positions. This leaves other choices of the four-check space and changes involving multiple original coordinates open. [Puncture results](punctured_tail.json)

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$p = 'experiments/quadratic_sections'
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Werror "$p/fourier_tail.cpp" -o "$p/fourier_tail.exe"
foreach ($target in 0,12,24) { python "$p/fourier_tail.py" --solver "$p/fourier_tail.exe" --target $target }
python "$p/punctured_tail.py"
```

## Independent coefficients on four multiplicative cycles

Write each retained point as x = g^j h with j in {0,1,2,3} and h in the subgroup of order 51. On block j multiply the coefficient of x^e by g^a and the coefficient of x^17 by g^(17c), independently of the other blocks. Global coefficient relabelling fixes both scalings on the first block to one.

Allowing both scalings in GF(16)* on each remaining block gives 11,390,625 labelled choices per exponent. Both baseline codes reappeared. A third inequivalent [204,20,82] has **3,876 minimum words** and comes from exponent 9. Its pairs of phase indices on the three variable blocks are (8,0), (11,6) and (9,6), where the quadratic exponent a is 17 times the first index for this subfield run. Each of the three weight multiplicities occurred on twelve labelled choices. Python rebuilt a representative of every (distance, multiplicity) class and checked every binary message. The parameter cell already appears in the table above. [Matrices and spectra](block_verified.json)

The native search partitions nonzero messages into orbits under h ↦ g^5 h, whose coordinate permutations preserve all four blocks. Each orbit is counted with its actual size. Messages with c = 0 first eliminate quadratic phase choices independently of the norm phases. Messages with a = 0 likewise eliminate norm phase choices. AVX-512 byte comparisons then test 15 remaining norm scalings together. The full-field mode allows all 255 nonzero quadratic scalings independently, for 55,962,140,625 labelled choices per exponent. It records each completed first-phase shard atomically and resumes from the first missing shard.

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$p = 'experiments/quadratic_sections'
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Werror "$p/block_phases.cpp" -o "$p/block_phases.exe"
python "$p/block_phases.py" --solver "$p/block_phases.exe"
python "$p/block_phases.py" --solver "$p/block_phases.exe" --full 3 9
```

The full-field census finished for the six distinct eight-element doubling orbits modulo 51, represented by 1, 3, 5, 9, 11 and 19. Across 335,772,843,750 labelled choices, the best distance was 82. The same three (exponent, distance, multiplicity) classes survived, with twelve labelled choices each. The raw shard files retain counts even when no design survived. [Exponents 3 and 9](block_verified_full_3_9.json) · [Other exponents](block_verified_full_1_5_11_19.json)

## Inversion and arbitrary signs on norm circles

**December 7 priority update.** Li, Li and Sun reported distance 88 for every binary length 208–216 at dimension 19 in their December 4 preprint. The four +4 entries at lengths 208–211 count as ties in the tracker. The counts below describe the earlier comparison. [Published parameters](https://arxiv.org/html/2612.07669v1#S5.T4) · [Current comparison and handoff](../../CODEX.md)

**[208,19,88]** improves the checked lower bound by four. Across the inversion family, 27 parameter cells clear the live Grassl, MinT, Chen and local comparisons. Twenty-five are additional cells and two raise the distances previously obtained at [202,19] and [203,19]. Two other verified codes at [189,19] and [190,19] match bounds implied by Chen's records. Python and the independent C enumerator checked the exact rank or full row-space size, distance and minimum-word counts of all 29 matrices. The intervention contributes 25 cells to the earlier total of 27 across GF(2) and GF(8), bringing the cumulative count to 52 distinct cells above the compared bounds. [All matrices, recipes and C checks](inversion_cells.json) · [Comparisons](inversion_comparison.json) · [Grassl at length 208](https://www.codetables.de/BKLC/BKLC.php?q=2&n=208&k=19)

The 16-dimensional core evaluates Tr(ux + ax^127) on selected nonzero points. Squaring inside the trace makes the second term Tr(a²/x), so this is a restriction of the classical dual Melas (Kloosterman) code. Partition GF(256)* into the 15 cosets of the subgroup of order 17. A binary sign vector complements entire retained circles. Search for a small linear space of sign vectors for which every translate of the core meets the target distance. This combines a known trace code with an explicit choice of evaluation domain and sign space. Historical priority for the resulting parameters remains open. [Trace construction in van der Vlugt and Schoof](https://reneschoof.github.io/vdvhecke.pdf)

The scan covered 304 domain classes of length at least 128 for each of the 29 nonlinear degree-eight Frobenius orbits of exponents. Here degree eight refers to the size of the exponent's doubling orbit. For each retained domain and sign pattern the minimum is evaluated over multiplicative orbits of the 16-bit core messages. The zero translate uses nonzero messages only. The size-17 pure repetition on each circle bounds the distance of every sign subcode, so known binary upper bounds at the small outer length remove impossible dimensions. A reduced-echelon-basis search checks the remaining forbidden sign patterns. Exponent 127 supplied all three direct cells that improved the search thresholds. [Census hashes](outer_census.json) · [Sign bases, generators and exact spectra](outer_127.json)

| Direct code | Minimum words | Retained-circle mask | Binary sign basis |
|---|---:|---:|---|
| [187,19,74] | 136 | 7663 | 409, 682, 1228 |
| [204,18,86] | 9,027 | 15855 | 819, 1365 |
| [204,19,84] | 408 | 15855 | 819, 1365, 2457 |

For the last code the minimum weights in its eight cosets of the core, in binary sign-message order, are 88, 86, 86, 86, 86, 86, 86 and 84. Appending the three sign bits and their parity gives weight two on six nonzero signs and weight four on the last. Every nonzero word of the resulting [208,19] code has weight at least 88, and 23,562 attain 88. The search tested short sign-only suffixes up to attainment of the core distance. Its saved descendants also use parity extension, shortening, puncturing and column repetition.

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$p = 'experiments/quadratic_sections'
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Werror "$p/circle_costs.cpp" -o "$p/circle_costs.exe"
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Werror "$p/kernel.cpp" -o "$p/kernel.exe"
$powers = (python -c "print(' '.join(str(e) for e in range(2,255) if len({(e<<j)%255 for j in range(8)})==8 and e==min((e<<j)%255 for j in range(8))))").Split(' ')
python "$p/circle_outer.py" --cost-solver "$p/circle_costs.exe" --kernel-solver "$p/kernel.exe" @powers
gcc -O3 -march=native independent_verify.c -o "$p/independent_verify.exe"
python "$p/inversion_cells.py" --checker "$p/independent_verify.exe"
python "$p/compare.py" --inversion
```

## Partial circles and a minimum-weight transform

The length-187 inversion domain is the length-204 domain with circle 13 removed (numbering from zero). Allowing part of a circle widened the range of lengths. The unscaled search and its elementary descendants improve **12 cells** against the public and previous local bounds. Ten are new parameter positions for this search and two raise earlier results. The cumulative total is **62** across GF(2) and GF(8). Among the new positions are [194,19,78] and [218,19,90], each two above the comparison floor. All 12 saved matrices passed both the Python and standalone C exhaustive enumerators. [Certified matrices](partial_cells.json) · [Bound comparisons](partial_comparison.json) · [Grassl at length 218](https://www.codetables.de/BKLC/BKLC.php?q=2&n=218&k=19)

For a proposed pool of 17 new coordinates, group every nonzero message by the bit pattern v it generates on the pool. Store the smallest weight on the fixed coordinates and its multiplicity in each group. Each retained subset S then has distance min over v of g(v) + |v ∩ S|. To get all 131,072 answers at once, process one bit at a time. Replace each pair of entries (a,b) by (min(a,b), min(a,b+1)), adding multiplicities whenever the two alternatives tie. The two outputs correspond to dropping or retaining that bit. This exact transform permits separate choices of the circle, phase and sign. A small control exhausts every puncturing with an independent direct enumeration.

The first pass used 136 pools extending a seed, 464 pools replacing some or all of a retained circle at its original location, and 1,568 pools moving to another circle after removing one. Each case allows every linear sign assignment that is constant over its pool. The input parents and their selected short-tail variants are listed in the recipes. [Addition](partial_circle_add_0.json) · [Puncturing](partial_circle_puncture_0.json) · [Circle exchanges](partial_circle_exchange_0.json)

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$p = 'experiments/quadratic_sections'
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Werror "$p/partial_circle.cpp" -o "$p/partial_circle.exe"
foreach ($mode in 'add','puncture','exchange') { python "$p/partial_circle.py" --solver "$p/partial_circle.exe" --mode $mode }
python "$p/partial_cells.py" --checker "$p/independent_verify.exe" partial_circle_add_0.json partial_circle_puncture_0.json partial_circle_exchange_0.json
python "$p/compare.py" --campaign partial
```

## Coverage of additional families

* The arbitrary-sign search covered all 29 nonlinear eight-dimensional trace exponents on the 520 classes of order-15 domains. Moving the inversion pole away from zero was tested on every domain class for both subgroup orders. One pole from each multiplicative coset suffices by coordinate scaling. After a pole shift the distance calculation uses every one of the 65,535 nonzero core messages. These runs produced zero improvements. [Order-15 census](outer_h15_census.json) · [Shifted order 15](outer_h15_shifted_census.json) · [Shifted order 17](outer_shifted_census.json)
* The joint sign-and-tail search with up to four signs and seven appended coordinates left five cases at its initial search limit, all on the 204-point domain. A second run with up to five signs and eight appended coordinates closed those five. One additional eight-coordinate case reached its limit and remains open. [Initial census](joint_127_all_4_7_200000.json) · [Deeper search](joint_127_15855_5_8_200000000.json)
* Two- and three-block experiments used independent phase scalings in cyclic trace constituents. The native code keeps nondominated distance profiles over all block sign patterns. The Python driver tries linear sign spaces and short tails against those exact profiles. A direct GF(8) control checks the complete profile frontier. The runs covered fields of binary degrees 7, 8, 9, 10, 11 and 12, spanning block orders 65, 73, 85, 89, 91, 93, 105, 117 and 127. None produced a cell above the comparison floor. [Native search](cyclic_constituents.cpp) · [Driver and controls](cyclic_constituents.py) · [73-point blocks](constituents_9_73_2_3.json)
* An independent lift tried adding a single monomial trace to each inversion parent and its selected tails, with every circle sign and tail offset available. For each of 421 offsets including zero, AVX-512 evaluated the minimum distance of every sign translate to the full 16-dimensional core. No extension surpassed its comparison floor. [Exact results](coset_lift_all.json) · [Native search](coset_lift.cpp)

## Coordinate exchanges around the two length-208 near misses

Appending the saved four checks to the power-9 and power-3 length-204 seeds gives binary [208,20,82] matrices with six and 24 minimum words, respectively. The exchange search keeps length and dimension fixed and targets distance 83. For each seed, every single position and all 21,528 pairs failed even with arbitrary replacement columns. The budgeted three-column search left 16,218 triples open on the six-word seed and 1,234 on the other, out of 1,478,256 per seed. These are local statements about two specified matrices. [Power-9 pairs](exchange_radius_9_2_5.json) · [Power-3 pairs](exchange_radius_3_2_5.json) · [Power-9 triples](exchange_radius_9_3_5_b128.json) · [Power-3 triples](exchange_radius_3_3_5_b128.json)

After removing r coordinates, each message of punctured weight w needs at least 83−w hits in the r replacement columns. A message needing all r hits imposes the same affine equation on every column. The program enumerates column differences in the homogeneous solution space, then solves for their common translation. For three replacements the exact alternative writes them as x, x+u and z. With u fixed, a demand for two hits forces one linear equation on x or z. Enumerating the smaller residual affine space leaves only linear equations for its partner. Related coding-theory work studies targeted extensions of low-weight words. [Prior work on (l,s)-extensions](https://www.sciencedirect.com/science/article/pii/S0012365X07010138)

A second search adds a shared, arbitrary 20-bit vector b to each coordinate in a selected support S. A message m either keeps its weight or flips every bit in S, according to m·b. If only one outcome reaches 83, it forces an equation on b. This tests all directions for a support without enumerating them. Both seeds failed on all 75,760,620 four-position supports. Arbitrary four-column replacements have additional degrees of freedom. The controls compare the feasible-support count to Python brute force, including positive cases, and independently enumerate each returned witness.

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$p = 'experiments/quadratic_sections'
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/exchange_radius.cpp" -o "$p/exchange_radius.exe"
python "$p/exchange_radius.py" --solver "$p/exchange_radius.exe" --power 9 --radius 2 --control
python "$p/exchange_radius.py" --solver "$p/exchange_radius.exe" --power 9 --radius 3 --branch-budget -1
python "$p/exchange_radius.py" --solver "$p/exchange_radius.exe" --power 9 --radius 4
```

## Recombining two verified partial-circle generators

Treat each parent's columns as a multiset in the same binary message coordinates. Fix the multiset intersection and apply the subset transform to the remaining columns from both parents. This optimizes the distance separately at every offspring length and includes both parents. Among 21 distinct input multisets, 61 same-dimension pairs differed by at most 20 columns. All 13,036,172 labeled subsets together gave zero improvements over the existing local floors. The subset count includes overlap between pairs. [First recombination census](recombine_20_c4d5311b1b7d.json)

For more distant pairs, the driver also supports windows anchored at either parent. It alternates uniform sampling, preferentially pairing equal 16-bit trace labels, and selecting coordinates by their incidence with a sample of minimum words. Each window is solved exactly. The sample covers part of the full space between its parents. The report saves the random seed and the individual column multisets for replay. [Recombination driver](recombine.py)

```powershell
$sources = 'partial_circle_add_0.json','partial_circle_puncture_0.json','partial_circle_add_335ae7912b80.json','partial_circle_puncture_335ae7912b80.json'
python "$p/recombine.py" --solver "$p/partial_circle.exe" --limit 20 @sources
python "$p/recombine.py" --solver "$p/partial_circle.exe" --limit 17 --windows 12 @sources
```

The larger exact pass covered 76 parent pairs and 80,145,036 labeled subsets. The sampled pass covered 1,183 windows and 149,875,340 labeled subsets. Both returned zero improvements. On each length-208 near miss, all 3,091,033,296 five-position supports also failed for the shared-vector trade. [Exact crossover](recombine_23_c4d5311b1b7d.json) · [Sampled crossover](recombine_17_c4d5311b1b7d_w12_s41297.json) · [Five-position result on the six-word seed](rank_one_trade_9_5.json)

## A nonsplit torus and the dual Zetterberg code

Evaluate the absolute trace of a·tʲ for all a in GF(65536), with t of order 257. Enumeration of the intact length-257 code gave dimension 16 and distance 114. Removing t⁰ leaves 16 Frobenius orbits of length 16. We tried every union of at least eight of these orbits, then searched for an arbitrary linear space of signs constant on the retained orbits. Of 39,203 domains, 4,006 survived the base-distance screen. None surpassed the checked floors. The full weight spectrum, thresholds by length, selected masks and distance-table digest are saved. [Complete census](zetterberg_65536.json) · [Trace construction and its relation to dual Melas weights](https://who.paris.inria.fr/Pascale.Charpin/ChHeZi06.pdf)

## Joint partial-circle shapes, signs and tails

Retaining an arbitrary subset of a 17-point circle leaves 7,712 shapes up to rotation, including the empty and full shapes. A rotation preserves all full-circle weights. For a fixed core-message orbit and fixed partial sign, minimize the partial weight over the same 17 rotations of the message. This gives the exact distance of each sign translate. The single-shape AVX-512 solver takes the minimum or maximum overlap according to the sign. The all-shape solver first groups messages by their rotated 17-bit patterns, then computes all subset distances with a saturating byte minimum-weight transform. Spot checks directly enumerated the 65,536 core messages, including cosets with the partial sign set. [Single-shape driver](partial_signs.py) · [All-shape transform](necklace_costs.hpp) · [Tail search and coverage](necklace_signs.py)

We used the exact tables to screen short tails. A rank-r sign space needs 2ʳ−1 distinct nonzero sign vectors. A tail consisting of t nonzero columns contributes exactly t·2ʳ⁻¹ ones across those messages. These yield a necessary test on the best coset distances before the embedding search. The per-cell domain cap and per-query branch budget in the filenames limit the embedding stage. Each report distinguishes exhausted cases from cases reaching the budget. [Direct pass across 187 selected domains](partial_signs_c4d5311b1b7d_1_5_6_200000.json) · [One all-shape pass](necklace_7663_13_0_5_6_24_100000.json)

## All binary one-word residuals with guaranteed dimension

For weight function f on the message space and a center v of weight w, the weight of u restricted to the zero coordinates of v equals (f(u)+f(u+v)−w)/2. If 0<w<2d, the only messages vanishing on those coordinates are 0 and v. For every weight sum in increasing order we convolve its pairs of nonzero weight shells using a Walsh transform. The first nonzero count for v gives the residual distance. Dividing that count by two gives its multiplicity. The native program finishes sparse survivors by pairing directly. Python checks three small matrices against explicit puncturing and complete enumeration for every eligible center.

Across 50 saved parent matrices this tested 26,476,466 centers. The count includes centers in related parent matrices. No residual beat its comparison floor. At length 120 and dimension 18, some residuals attained the existing distance 44. [Per-parent residual maxima and witnesses](residual_xor_0f6f70bd9fa4.json) · [Native XOR convolution](residual_xor.cpp)

```powershell
$p = 'experiments/quadratic_sections'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$env:OPENBLAS_NUM_THREADS = '1'
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/circle_costs.cpp" -o "$p/torus_costs.exe"
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/partial_signs.cpp" -o "$p/necklace_costs.exe"
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/joint_signs.cpp" -o "$p/partial_joint.exe"
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/residual_xor.cpp" -o "$p/residual_xor.exe"
./.venv/Scripts/python.exe "$p/zetterberg.py" --cost-solver "$p/torus_costs.exe" --kernel-solver "$p/kernel.exe" --top 65536
./.venv/Scripts/python.exe "$p/necklace_signs.py" --solver "$p/partial_joint.exe" --cost-solver "$p/necklace_costs.exe" --circle 13
python "$p/residual_xor.py" --solver "$p/residual_xor.exe" partial_cells.json inversion_cells.json extensions.json matrices.json
```

## Complementary supports across two missing circles

Use the eight nonzero quadratic residues modulo 17 on the first missing circle and their nine-position complement on a second circle. Each circle has its own sign assignment. The search tests every relative rotation and every subset of each resulting 17-position pool. The phase-zero run covered 42,432 pools and 5,561,647,104 labeled subsets, with zero direct improvements. Several ties have relatively few minimum words, including 26 at [196,19,78] and 16 at [215,18,88]. The append driver reconstructs the recorded winner and checks its distance and multiplicity before testing arbitrary tails of one to three columns. Its status 3 is a witness; status 4 means the search reached its budget. [Legendre-pair frontier](pair_pools_legendre_0.json) · [Pool generator](legendre_pairs.py) · [Tail retest](frontier_tail.py)

## Two additional cells from a tied length-220 matrix

The phase-11 partial-circle winner at [220,19,90] has 255 minimum-weight messages. All 255 take the value one on the same binary linear functional, represented by column 61057 in the saved row basis. Appending it gives **[221,19,91]**. Overall parity gives **[222,19,92]**. The respective minimum-word counts are 982 and 3,492. Both Python and standalone C enumerated all 524,288 messages for each matrix. Each distance improves the strongest checked Grassl, MinT, Chen and local comparison by one. These are two distinct additional cells, bringing this campaign to 46 binary and 18 octary cells. [Generator matrices and C verification](neighborhood_cells.json) · [Live comparisons](neighborhood_comparison.json) · [Source recipes](frontier_tail_partial_circle_add_335ae7912b80_30000.json)

The expanded phase search covered 34,544 addition pools, 117,856 puncturing pools and 398,272 exchange pools. Its best direct cells were already covered. The length-220 tie motivated retaining enough information to reconstruct every candidate's minimum words. The native search records intermediate minimum-weight tables and traverses only branches attaining the final minimum. Each attaining message contributes one equation for the prospective check. Inconsistency stops the traversal. An exhaustive six-position control checks every subset against direct word enumeration. The phase-11 recovery run reproduced both certified cells, with 40 feasible shapes among 29,736 tested shape and pool combinations. [Native implementation](active_minima.cpp) · [Recovery result](active_minima_15855_4_11_12.json)

```powershell
$p = 'experiments/quadratic_sections'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/active_minima.cpp" -o "$p/active_minima.exe"
python "$p/active_minima.py" --solver "$p/active_minima.exe" --mask 15855 --circle 4 --phase-start 11 --phase-stop 12
python "$p/partial_cells.py" --campaign neighborhood --checker "$p/independent_verify.exe" frontier_tail_partial_circle_add_335ae7912b80_30000.json
python "$p/compare.py" --campaign neighborhood
```

## Three inequivalent witnesses at each of two new parameter sets

The length-170 parent for trace exponent 9 and domain mask 14043 ties the checked binary distance 68 at dimension 17. Splitting its messages by the added sign bit gives minima 72 in the zero coset (excluding the zero word) and 68 in the one coset. Repeating the sign column three times gives **[173,17,71]**. Four copies give **[174,17,72]**. Both improve the strongest checked lower bound by one. Trace exponents 39 and 111 work on the very same domain. The three minimum-word counts at length 173 are 749, 544 and 612 respectively. At length 174 they are 3,979, 5,134 and 5,202. These counts distinguish the three equivalence classes at each length. The two parameter sets bring the cumulative number of distinct improved cells to 48 binary and 18 octary. [Certified matrices](domains_cells.json) · [Table comparisons](domains_comparison.json) · [Standalone C verification of all six matrices](domain_inequivalence.json)

The parent survey tested 29 exponents on 304 domain representatives of subgroup order 17 and 520 of order 15. The search retained 6,439 and 8,954 parent recipes respectively. For each retained sign basis it optimized tails of up to six columns. Exponents 9, 39 and 111 on order 17 produced the two improved cells. The order-15 survey produced none. The independent all-phase length-220 extension search covered 34,680 pools and 22,397,943 shape/pool combinations. Of these, 6,120 allowed an improving check, recovering the two known length-221 and length-222 cells. [Parent search](domain_bank.py) · [Partial-circle descendants](domain_mine.py) · [First phase shard](active_minima_None_None_0_16.json)

```powershell
$p = 'experiments/quadratic_sections'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($e in 9,39,111) {
    .venv/Scripts/python.exe "$p/domain_bank.py" --power $e --cost-solver "$p/circle_costs.exe" --kernel-solver "$p/kernel.exe"
}
python "$p/partial_cells.py" --campaign domains --checker "$p/independent_verify.exe" domain_bank_9_4_3_6.json
python "$p/compare.py" --campaign domains
python "$p/domain_witnesses.py" --checker "$p/independent_verify.exe"
```

## Seven-point rays of a binary degree-nine field

Identifying GF(512) with a three-dimensional vector space over GF(8) groups nonzero field elements into seven-point projective rays. A degree-four Denniston arc and five related subsets supply the evaluation domains. The driver checks the arc's 0-or-4 line intersections. Across 128 charts and 55 exponents, 9,824 of 42,240 domain/exponent pairs passed the near-distance screen. No dimension-18 improvement appeared. Affine and quadratic sign tests on 99 selected chart/shape/exponent combinations each found no further cells. The quadratic tests sent 93 requests to the embedding solver, which excluded them all. [Ray construction](arc_rays.py) · [Core survey](arc_rays_128_2_all.json) · [Quadratic sign search](arc_signs_arc_rays_128_2_all_3_2_8_100000.json)

## Testing what made the two length-170 descendants work

Jointly choosing up to three sign generators and nine tail columns over all 29 tested monomials and both subgroup orders produced no additional parameter cells. Of 715,488 domain/rank/tail requests surviving the initial table tests, the core distance excluded 712,758. A bound on the total weight a suffix can add excluded 2,545. The embedding solver excluded the remaining 185 without reaching its search budget. The run includes overall parity extensions. [Joint search](domain_joint.py) · [Exponent-9 results](domain_joint_17_9_3_9_50000.json)

The exponents 9 and 111 agree modulo 17. Their binomial sum with any field coefficient therefore preserves the circle action, a special case of the cyclotomic polynomial form studied by [Zieve](https://arxiv.org/abs/0707.1110). Across 256 coefficients and 304 domain representatives, the unextended core distance excluded 77,823 of 77,824 candidates. The remaining candidate also failed to improve the comparison after optimizing an arbitrary circle sign, up to 12 copies of its column, and parity. Each coefficient shard checks a core distance against direct Python enumeration. [Binomial experiment](binomial_core.py) · [First shard](binomial_17_9_111_0_16_12.json)

An exact hyperplane search tested 24,975 saved matrices before and after every possible single-coordinate puncture, considering overall parity in either case. Excluding a light word with message m from a hyperplane imposes the equation m dot c = 1 on its normal. After a puncture at position j the equations also cover words exactly at the target distance whose j-th bit is one. All systems failed to give an improvement. The driver checks the native solver against every nonzero normal on a small code. [Native solver](hyperplane_switch.cpp) · [Replay and exhaustive control](hyperplane_switch.py)

A more flexible search fixes the strong subcode B and moves its weak coset a+B by a freely chosen binary vector. At fixed switch weight t and target d, every word w of the original coset imposes the linear inequality 2 times the overlap of the switch and w at most wt(w)+t-d. CP-SAT proposes switch positions. A full enumeration of the coset supplies violated inequalities or verifies a witness. Each result distinguishes an infeasible shell from a timeout and records the source matrix and any successful switch. [Coset search](coset_switch.py)

```powershell
$p = 'experiments/quadratic_sections'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$env:OPENBLAS_NUM_THREADS = '1'
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/joint_signs.cpp" -o "$p/joint_signs.exe"
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/hyperplane_switch.cpp" -o "$p/hyperplane_switch.exe"
.venv/Scripts/python.exe "$p/domain_joint.py" --power 9 --cost-solver "$p/circle_costs.exe" --solver "$p/joint_signs.exe"
.venv/Scripts/python.exe "$p/binomial_core.py" --cost-solver "$p/circle_costs.exe" --start 0 --stop 16
.venv/Scripts/python.exe "$p/hyperplane_switch.py" --solver "$p/hyperplane_switch.exe" domain_bank_9_4_3_6.json
uv run --no-project --with ortools==9.15.6755 --with numpy -- python "$p/coset_switch.py" --seconds 12
```

At length 170 the three tested cosets have minimum 68 and their complementary subcodes have minimum 72. A coset of minimum 69 would improve the length-170 comparison immediately. At length 220 the corresponding minima are 90 and 91. Across four parents, CP-SAT proved 26 specified switch weights infeasible and reached the 12-second limit on 14. An AVX-512 tabu search maintained the exact weights of every coset word after each flip. Four 3,000-step walks per parent gave no new cells. At length 220 a five-coordinate change kept minimum 90 and reduced its multiplicity from 255 to 251. Every reported center was independently enumerated in Python. [Exact-shell example](coset_switch_9_12_1_2_3_4_5_6_8_12_18_24.json) · [Native walk](coset_walk.cpp) · [Length-220 walk](coset_walk_220_0_4_3000.json)

The 170 coordinates are precisely the field elements whose exponents are 0 or 1 modulo 3. This permits different coordinate partitions from the original ten circles of size 17. The orbit search generates affine permutations of the exponents preserving the evaluation domain, then takes every combination of signs on their orbits. Adding an orbit-constant word already in the core yields the same coset, so one representative suffices in each such class. The native solver compares 64 right-half distances at a time and verifies surviving centers against all core words. Across the four length-170 cores, the completed narrow searches tested 1,621,521,240 partition/center combinations with no new cells. The same center can occur in several partitions. [Orbit construction and small exhaustive control](orbit_cosets.py) · [AVX-512 solver](orbit_cosets.cpp)

Length 136 supplies a second target. Exponents 31 and 91 on mask 3929 give a dimension-16 core of distance 56. A new coset of distance 53 would give [138,17,55] with two sign columns and [139,17,56] with three. For each exponent, 22,133,012 partition/center combinations fell short of 53 in the completed search. Seven additional partitions per exponent have 34 free sign bits. A restartable driver splits each of these spaces, and the 34-bit space at length 170, into 256 disjoint slices. A slice records its exact coverage and witnesses. The small control checks that the counts over disjoint slices sum to the direct exhaustive count. [Length-136 search](orbit_cosets_m3929_31_1_34_26_t12.json) · [Sharded driver](orbit_shards.py)

```powershell
$p = 'experiments/quadratic_sections'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$env:OPENBLAS_NUM_THREADS = '1'
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/coset_walk.cpp" -o "$p/coset_walk.exe"
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/orbit_cosets.cpp" -o "$p/orbit_cosets.exe"
.venv/Scripts/python.exe "$p/coset_walk.py" --solver "$p/coset_walk.exe" --steps 3000 --trials 4
.venv/Scripts/python.exe "$p/orbit_cosets.py" --solver "$p/orbit_cosets.exe" --mask 3929 --powers 31 91 --max-orbits 34 --cap 26 --tail-screen 12
.venv/Scripts/python.exe "$p/orbit_shards.py" --solver "$p/orbit_cosets.exe" --mask 3929 --power 31 --start 0 --stop 16
```

## Four quaternary cells from a relative trace

The GF(4) parent **[221,9,152]** uses 13 multiplicative circles of order 17 in GF(256). Its first eight generator rows evaluate the relative traces of ux and ax⁵, with each coefficient ranging over a GF(4) basis of GF(256). The ninth row assigns one GF(4) symbol to each circle. It has 9,486 minimum words, and every word has even weight. Puncturing the final one, two or three coordinates gives three more improved cells. Both the Python enumerator and the separate C program checked all 262,144 messages of each matrix. The C program also verified GF(4) rank. [Matrices, enumeration logs and live comparisons](relative4_cells.json) · [Parent recipe and search results](relative4_signs_relative4_17_51_12_all_1000000.json) · [Dashboard records](../../records_quadratic_gf4_relative_trace.json)

| Length | Dimension | Distance | Minimum words | Strongest checked lower bound |
|---:|---:|---:|---:|---:|
| 218 | 9 | 149 | 3,099 | 148 |
| 219 | 9 | 150 | 4,539 | 149 |
| 220 | 9 | 151 | 6,540 | 150 |
| 221 | 9 | 152 | 9,486 | 151 |

The bounds include Grassl and MinT live queries, Chen's 340 quaternary QC/QT listings with elementary derivations, the Grassl snapshot, and local and external records. These four cells bring the cumulative count to 48 binary, 4 quaternary and 18 octary. The parent is one construction. The other three parameter improvements follow by puncturing it.

The initial search covered 59 trace exponents and 1,633 domain representatives at subgroup orders 15 and 17. It identified 93 exponent/domain pairs with room for an additional row and a short suffix. At order 17 the sign solver found two successful recipes for the same parameter set and excluded 83 others. At order 15 it excluded four and reached its node budget on four. Each branch assigns a field symbol to one circle. For each core word, its current number of zeros plus the fewest additional zeros possible on the remaining circles bounds the branch. The higher-dimensional search uses the same symbol counts translated by all four multiples of each previously chosen row. Its intermediate row choices are heuristic. [Relative trace implementation](relative4.py) · [AVX-512 sign solver](relative4_signs.cpp) · [Higher-dimensional search](relative4_tower.py)

```powershell
$p = 'experiments/quadratic_sections'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$env:OPENBLAS_NUM_THREADS = '1'
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror "$p/relative4_signs.cpp" -o "$p/relative4_signs.exe"
gcc -O3 -march=native independent_verify_gf4.c -o "$p/relative4_verify.exe"
.venv/Scripts/python.exe "$p/relative4.py" --subgroup 17
.venv/Scripts/python.exe "$p/relative4_signs.py" --solver "$p/relative4_signs.exe" relative4_17_51_12_all.json
.venv/Scripts/python.exe "$p/relative4_cells.py" --checker "$p/relative4_verify.exe" relative4_signs_relative4_17_51_12_all_1000000.json
```

## Binary quotient functions, norm forms and two-check obstructions

For the six selected binary cores at lengths 136 and 170, all 200,787 four-dimensional subspaces of GF(2)⁸ were represented for each core. The test allowed any Boolean function constant on cosets of the selected subspace. A second test used every normalized GF(16) quadratic form with the norm's nonzero polar form and every GF(16)-linear perturbation. A third used two four-dimensional spread templates, 128 coordinate charts and two centers per chart. The tests covered 18,243,584 parallel-flat, 56,237,056 norm-form and 517,996,544 spread partition/center combinations after quotienting by core words. None attained its improvement target. The norm-form test recovered the known coset of minimum 68. The spread templates were inspired by constructions of bent Boolean functions. [Partitions and equivalence checks](additive_flats.py) · [Bent functions from partial spreads](https://link.springer.com/article/10.1007/s10623-022-01097-1)

The binary solver also tested two arbitrary appended columns, one hyperplane restriction plus one appended column, and codimension-two restrictions on 24,975 matrices. For a set of light messages R, write W(v) for the sum of (−1) to the power m dot v over m in R. If the common kernel of checks a and b misses R, then W(a)+W(b)+W(a+b) equals −|R|. At least one direction has Walsh coefficient at most −|R|/3. The solver enumerates such directions and solves binary equations for the second check. It handles messages requiring both appended columns to be one. No direct test yielded a further improved cell. A separate coset survey of 67 higher-dimensional parent matrices tested 1,640,324,019 combinations of field-function partitions and centers, also without a new cell. [Two-check solver](two_checks.cpp) · [Exhaustive small controls](two_checks.py) · [Higher-dimensional coset survey](bank_cosets.py)

There is a simple reason a single arbitrary binary column often fails on these parents. Suppose an odd-order subgroup acts on complete circles and its action on both trace-coefficient components has no fixed directions. Any proposed linear check hitting every light word can be summed over the group. The sum still equals one on every light word because the light words are invariant as a set and the group has odd order. On the two trace components the summed check vanishes by the geometric-series identity. Only sign coefficients remain. Thus an improving single check exists exactly when a sign-only check works. On a pure trace core every hyperplane subcode retains a minimum word. This argument also applies after appending sign-only columns. Puncturing an individual point can break the symmetry.

## Two quaternary improvements from three circles

On the order-51 subgroup of GF(256), use the relative traces of ux and ax³ and two independent rows that are constant on each order-17 circle. With suitable checks on those two rows this gives **[52,10,29]** and **[53,10,30]** over GF(4). The respective minimum-word counts are 2,652 and 3,468. Grassl and MinT gave 28 and 29. Independent Python and C enumeration checked each generator against all 1,048,576 messages. These additions bring this experiment to 48 binary, 6 quaternary and 18 octary parameter improvements against the checked comparison sources. [Matrices and comparisons](relative4_cells.json) · [Length-52 construction](relative4_tower_relative4_17_51_12_all_r2_fresh_2_120000_all_0_0_n1_119.json) · [Length-53 construction](relative4_lines_17_1_85_12_500000.json)

The two sign coefficients give five projective message directions. A nonzero suffix column vanishes on exactly one direction. If their coset minima are c₁,…,c₅, a suffix of t columns achieves distance d precisely when the core distance is at least d, every cᵢ+t is at least d, and the sum of max(0,d−cᵢ) is at most 4t. The solver uses this condition to choose the suffix exactly. For length 53 the five minima were 28,29,28,29,28. A separate search also reached distance 30 by appending an arbitrary column to the length-52 code. Its Walsh transform counts light messages orthogonal to each candidate column. [Projective search and brute-force controls](relative4_lines.py) · [Arbitrary-column search](relative4_checks.py) · [Coordinate subset search](relative4_pool.py)

The three-circle phase experiment replaces the shared nonlinear coefficient a with aγⱼ on circle j. A global change of basis fixes γ₀=1. The native scan computes the exact core distance for candidates passing the screening threshold and all 21 projective sign minima for each survivor. Its small control compares every sign minimum against explicit enumeration. The output records the floor used for each target and the number of relative phase pairs tested. Quasi-cyclic codes already have a trace description in terms of their constituents. This experiment tests the particular coefficient and sign choices around the new matrices. [Phase search](relative4_twist.py) · [AVX-512 kernel](relative4_twist.cpp) · [Quasi-cyclic constituent and trace representations](https://link.springer.com/article/10.1007/s10623-024-01464-0)

```powershell
$p = 'experiments/quadratic_sections'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$env:OPENBLAS_NUM_THREADS = '1'
g++ -O3 -march=native -std=c++17 -fopenmp "$p/relative4_signs.cpp" -o "$p/relative4_list.exe"
g++ -O3 -march=native -std=c++17 -fopenmp "$p/relative4_twist.cpp" -o "$p/relative4_twist.exe"
.venv/Scripts/python.exe "$p/relative4_lines.py" --solver "$p/relative4_list.exe" --source relative4_17_51_12_all_r2.json --min-length 1 --max-length 85 --budget 500000
.venv/Scripts/python.exe "$p/relative4_twist.py" --solver "$p/relative4_twist.exe" --control
```

## A ternary improvement from weight divisibility

The phase-two bank contains a **[123,13,65]** ternary parent. Delete coordinate 121 (one-based) and append the two columns in the recipe. The resulting **[124,13,66]** has 3,160 minimum words. Python enumerated all 1,594,323 messages, and an independent C program confirmed rank, distance and multiplicity. At verification Grassl listed 65, MinT listed 64, and Chen's 410 ternary codes implied at most 63 by elementary derivations. The strongest previous local bound was 65. This is the first ternary addition in this experiment and brings its cumulative count across four fields to 73. [Parent bank](../../records_phase2_gf3.json) · [Matrix, spectrum and C verification](ternary_completion_cells.json) · [Grassl](https://www.codetables.de/BKLC/BKLC.php?q=3&n=124&k=13)

The construction has a short proof. Puncturing once leaves distance at least 64. For the remaining generator G, the two appended columns form a matrix B with BBᵀ=−GGᵀ over GF(3). Every word of the extended code therefore has zero self-inner-product. Each nonzero ternary symbol squares to one, so every weight is a multiple of three. The smallest possible nonzero weight is consequently 66. Ternary self-orthogonality is a classical source of divisible codes. The particular puncture and completion produced the parameter improvement here. [Construction and reproducible survey](ternary_completion.py) · [Ternary self-orthogonal codes in the literature](https://doi.org/10.1016/j.dam.2007.10.030)

```powershell
$p = 'experiments/quadratic_sections'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x5000
$env:OPENBLAS_NUM_THREADS = '1'
gcc -O2 -mpopcnt -fno-tree-vectorize independent_verify_gf3.c -o "$p/ternary_verify.exe"
.venv/Scripts/python.exe "$p/ternary_completion.py"
.venv/Scripts/python.exe "$p/ternary_completion_cells.py" --checker "$p/ternary_verify.exe" ternary_completion_1.json
```

The corresponding Hermitian completion over GF(4) tested 68 stored matrices, including every single-coordinate deletion. None of the 11,481 completions improved the floor by its parity guarantee. A second search tested rank-two suffixes of up to eight columns on the same bank. It placed projective check directions into candidate pools, screened planes using sampled light messages and used full enumeration to reject or certify proposals. No proposal exceeded its floor. The phase catalog records the completed searches over three-circle constituents in GF(64), GF(256) and, as runs finish, GF(1024). Each constituent is traced to GF(4). [Hermitian results](relative4_hermitian_1.json) · [Rank-two suffix experiments](relative4_lace_768_256_4_8.json) · [Phase catalog and target bounds](relative4_twist_catalog.json)

## Following divisibility across fields

Binary weight modulo four is a quadratic function of the message. The binary search factors the binary Gram matrix, then computes the remaining linear correction to weight modulo four. Two copies of the correction column suffice. An orthogonal transvection on the tentative suffix sometimes absorbs that correction for fewer columns. Each proposed matrix is checked for pairwise orthogonality and for generator weights divisible by four. The archived runs tested the stored matrices and the earlier signed-orbit bank, using representatives of the deletions under their cyclic symmetry. [Binary implementation](doubly_even.py) · [Per-run counts and replay hashes](doubly_even_catalog.json)

Over GF(5), a nonzero symbol has fourth power one. Quadratic monomials in each column give a matrix whose Gram matrix represents the fourth-power weight polynomial. Adding or deleting a column changes its rank by at most one. Over GF(9), the Hermitian Gram matrix of the same monomials represents weight modulo three. In the tested six GF(5) matrices the ranks were at least 21. In the 19 GF(9) matrices they were at least 73. After up to four deletions, reaching a zero or single-power residual would require more columns than the distance-rounding guarantee could afford in every case. [Exact rank obstructions](weight_tensor.json) · [Small-field controls](weight_tensor.py)

The ternary three-circle search tested 4,009,924 phase pairs in 361 exponent and position settings over GF(27), GF(81), GF(243) and GF(729). Its 13 projective sign directions give 13 possible two-dimensional sign spaces. Suffix allocation on each of their four directions is exact. These runs yielded no further improved cell. The search around the new length-124 code also tested periodic and single-constituent extra rows on its three length-40 blocks. The projective suffix solver computes each kernel and coset minimum by bit-parallel enumeration, then assigns columns under one incidence constraint per projective message. [Ternary phase search](ternary_twist.py) · [Periodic and constituent rows](ternary_coset.py) · [Projective suffix optimization](ternary_suffix.py)

## A ternary [89,12,48] from Han's [87,12,46]

Sunghyu Han's public [87,12,46] ternary generator has four final columns spanning just three dimensions. Removing those columns leaves an 83-coordinate matrix. Its message evaluations on the removed span split into one kernel and 13 projective classes. For each class, an AVX-512 enumerator found the exact minimum on the retained coordinates. An integer program selected six new columns in that same span. The resulting **[89,12,48]** code has 10,170 minimum words. Exhaustive Python and independent C enumeration checked all 531,441 messages. Grassl and MinT both listed 47. The cumulative count is 48 binary, 2 ternary, 6 quaternary and 18 octary cells above their checked comparison floors. [Han's public generator and attribution](https://www.codetables.de/BKLC/BKLC.php?q=3&n=87&k=12) · [Six-column recipe](ternary_suffix_all_8_15_5_1_public.json) · [Certified matrices and comparisons](ternary_completion_cells.json)

## Four ternary improvements from Kohnert's length-93 matrix

Axel Kohnert's public ternary [93,11,53] generator yields four improved dimension-10 cells. Set the message evaluation at coordinate 82 to zero (one-based indexing). At length 92, remove that zero coordinate and replace the last four columns by one representative of each projective point in their two-dimensional span. The new four-column block has weight three at every nonzero evaluation. Exhaustive enumeration gives **[92,10,54]** with 9,456 words of minimum weight. The other three edits also use coordinate 82. Their exact deleted and appended columns are in the replay records. [Original generator and attribution](https://www.codetables.de/BKLC/BKLC.php?q=3&n=92&k=11) · [First three edits](projective_lines_3_12_20000000.json) · [Length-92 edit](projective_shorten_3_93_11_shorten_0_10_20000000.json)

| Length | Dimension | Minimum distance | Minimum words | Highest comparison floor |
|---:|---:|---:|---:|---:|
| 90 | 10 | 52 | 3,312 | 51 |
| 91 | 10 | 53 | 5,058 | 52 |
| 92 | 10 | 54 | 9,456 | 53 |
| 93 | 10 | 54 | 6,000 | 53 |

Two independent implementations enumerated all 59,049 messages in each matrix. Comparisons include live Grassl and MinT entries, Chen's listings and their elementary descendants, the repository floor and the Grassl snapshot. These four cells bring this experiment series to 78 distinct improved parameter cells across the four fields. Four of those 78 share Kohnert's parent. [Full spectra, bounds, source hashes and replay data](ternary_completion_cells.json)

The search fixes a two-dimensional space of coordinate evaluations, then sorts the parent's messages by weight. The first message in each projective class gives an exact coset minimum after deducting the contribution of the removed columns in that class. For a two-dimensional quotient, each appended direction vanishes on exactly one projective message class. This gives integer capacities for allocating replacement columns without a general integer solver. The native implementation also tests subcodes obtained by restricting the quotient to a line or zero. An independent pass shortens or punctures the donor first and repeats the search. [Native implementation](projective_lines.cpp) · [GF arithmetic, reconstruction and controls](projective_lines.py) · [Two-stage search](projective_shorten.py)

Replay the published certificates from the stored discoveries with the following commands from the repository root. The parent hashes allow the source matrices to be checked independently of the external websites.

```powershell
$p='experiments/quadratic_sections'
gcc -O2 -mpopcnt -fno-tree-vectorize independent_verify_gf3.c -o "$p/ternary_verify_scalar.exe"
.venv/Scripts/python.exe "$p/ternary_completion_cells.py" --extend --checker "$p/ternary_verify_scalar.exe" projective_lines_3_12_20000000.json projective_shorten_3_93_11_shorten_0_10_20000000.json
```

## Two additional ternary parents and a distance-54 extension of Kohnert's code

Grassl and Han's [94,15,48] generator gives **[91,14,47]** (12,276 minimum words) after shortening on coordinate 92 and puncturing two more. One further shortening gives **[90,13,47]** (5,832 minimum words). A different edit of the same original generator gives **[91,13,48]** (16,686 minimum words). The final five original columns determine a five-dimensional quotient containing seven of the original 94 columns. Retain the other 87 columns, restrict the quotient to three dimensions and add four columns. Grassl's [98,15,49] separately gives **[98,14,50]** (4,554 minimum words) by one shortening and a two-for-three column exchange. [Grassl and Han's matrix](https://www.codetables.de/BKLC/BKLC.php?q=3&n=94&k=15) · [Grassl's length-98 matrix](https://www.codetables.de/BKLC/BKLC.php?q=3&n=98&k=15) · [Shortening discoveries](projective_shorten_3_all_shorten_8_10_20000000.json) · [Dimension-13 edit](ternary_quotient_94_15_5_2_8_10_8_96_15.json)

Kohnert's original [93,11,53] also yields **[94,11,54]** with 13,812 minimum words. The column space of its ternary Gram matrix has rank three and contains five of its coordinate columns. Remove those five, keep the remaining 88 and assign six new columns inside the same space. The new spectrum is supported on multiples of three. All five improvements in this section exceed their corresponding comparison floors by one. At this checkpoint the series has 48 binary, 11 ternary, 6 quaternary and 18 octary improved parameter cells. [Length-94 edit](ternary_quotient_93_11_5_2_8_10_8_96_15.json) · [Quotient enumeration](ternary_quotient.py) · [Matrices, spectra and independent checks](ternary_completion_cells.json)

The quotient search enumerates each allowed subspace by reduced row echelon form. It computes one weight minimum for each projective message class on the retained coordinates, restricts the resulting cost vector to each subspace, and searches for an allocation of new coordinates. Rank-one and rank-two allocation is exact. Rank-three allocation uses projective incidence inequalities followed by a bounded integer solver. A separate search fixed two of three ternary quotient directions and tried every third direction modulo their span. It found no additional improvement on the tested final blocks of Han's and Kohnert's matrices. [Adjacent-plane enumerator](ternary_neighbors.cpp) · [Small-instance exhaustive controls and driver](ternary_neighbors.py)

```powershell
$p='experiments/quadratic_sections'
g++ -O3 -march=native -std=c++17 -fopenmp "$p/ternary_profile.cpp" -o "$p/ternary_profile_v2.exe"
.venv/Scripts/python.exe "$p/ternary_quotient.py" --solver "$p/ternary_profile_v2.exe" --parent 94 15 --random 8 --budget 96
.venv/Scripts/python.exe "$p/ternary_completion_cells.py" --extend --checker "$p/ternary_verify_scalar.exe" ternary_quotient_94_15_5_2_8_10_8_96_15.json
```

## Quaternary Hermitian quotients, ternary dual checks and stronger binary cells

The repository's GPU-generated quaternary **[154,11,97]** code (entry 12 in `records_gf4_gpu.json`) has a Hermitian Gram matrix of rank three. Its column space contains just one coordinate of the generator. On the other 153 coordinates, the kernel of that quotient has distance 100. Selecting three or four replacement coordinates gives **[156,11,99]** with 2,040 minimum words and **[157,11,100]** with 4,335. Grassl and MinT listed 98 for both. The previous local floor at length 157 was 99. [Quaternary witnesses and bounds](field_cells_4.json) · [Quotient allocations](field_quotient_4_all_4_2_7_10_0_40_20000000.json)

A sparse dual check in Grassl's ternary [98,15,49] identified five coordinates spanning four dimensions. Their one-based indices are 86, 87, 88, 92 and 93. Remove them, restrict the four-dimensional quotient to three dimensions and add three columns. The resulting **[96,14,49]** has 3,402 minimum words. The previous checked floor was 48. The search finds short dual-check supports by matching scaled pair sums against one-, two- or three-column sums. It also tests unions of overlapping supports, with explicit sampling limits. [Winning support and matrix](dual_clusters_3_98_15_5_500000_600_30_24_20000000.json) · [Ternary certificate](ternary_completion_cells.json) · [Dual-check search](dual_clusters.py)

Two existing binary cells improved again. The new **[200,18,83]** and **[201,18,84]** have 2,366 and 5,616 minimum words. The series already counted those parameter pairs at distances 82 and 83. Grassl and MinT listed 81 and 82 respectively. The cumulative count at this checkpoint is **86 distinct cells** (48 binary, 12 ternary, 8 quaternary and 18 octary). [Binary certificates](field_cells_2.json) · [Binary line search](projective_lines_2_12_10000000.json)

The batched native quotient evaluator sorts a parent's projective messages by weight once. For each projected class the first matching message realizes its minimum. Subtracting the original columns' contribution within that class recovers its exact minimum on the retained coordinates. Direct enumeration on small codes checks every class independently over seven fields. Public quasicyclic parent polynomials can be replayed from the stored degree, block height, polynomial list and field representation. The importer expands them into circulants and checks their stated rank and minimum distance before admitting them. [Batched search and controls](field_quotient.py) · [Public parent importer](ternary_public.py) · [Independent verification and comparison](field_cells.py)

```powershell
$p='experiments/quadratic_sections'
g++ -O3 -march=native -fopenmp -std=c++17 "$p/projective_lines.cpp" -o "$p/projective_spaces.exe"
.venv/Scripts/python.exe "$p/dual_clusters.py" --q 3 --solver "$p/projective_spaces.exe" --parent 98 15 --probes 500000 --pool 600 --flats 30 --batch
.venv/Scripts/python.exe "$p/field_cells.py" --q 4 --checker "$p/relative4_verify.exe" field_quotient_4_all_4_2_7_10_0_40_20000000.json
```

## Four-dimensional replacement and finite-plane bounds

Grassl and Han's ternary [94,15,48] gives **[92,15,47]** with 22,230 minimum words. Its last four columns are independent. Removing them, retaining the other 90 and installing two chosen linear checks keeps dimension 15. Grassl and MinT listed 46. Two quaternary improvements came from different public matrices. The [93,11,56] parent gives **[87,10,53]** with 3,468 minimum words. Its construction keeps 80 coordinates and installs seven. The [134,10,88] parent gives **[130,10,86]** with 19,080 minimum words by keeping 126 coordinates and installing four. The highest comparison floors were 52 and 85 respectively. These three results brought the running count to 89 distinct improved cells. [Ternary recipe](field_quotient_3_94_15_5_3_7_10_12_120_20000000_inner4_batch.json) · [Quaternary recipes](field_quotient_4_all_5_3_7_10_0_64_20000000_inner4_batch.json) · [Public length-93 matrix](https://www.codetables.de/BKLC/BKLC.php?q=4&n=93&k=11) · [Public length-134 matrix](https://www.codetables.de/BKLC/BKLC.php?q=4&n=134&k=10)

Finite geometry rules out improvements at all 19 dimension-three GF(9) cells with differing bounds in the repository snapshot. Suppose a length-`n` generator improves the lower bound to `d` and put `r = n − d`. Replace any zero columns by nonzero columns, which preserves rank and can only increase distance. Each projective line then contains at most `r` generator columns, counting multiplicities. If a point has multiplicity `m`, summing over the ten lines through it gives `n + 9m ≤ 10r`. In each of the 19 cases, `n > 10r − 18`, so every point occurs at most once. The exact maximum size of an ordinary arc with line cap 3, 4, 7 or 8 is respectively 17, 28, 55 or 65. Each proposed length exceeds its corresponding maximum. [Daskalov and Metodieva, published arc bounds on page 131](https://www.moi.math.bas.bg/moiuser/~ACCT2012/b23.pdf)

Propagation by shortening, puncturing, padding and the minimum-word residual bound tightens 30 further snapshot upper bounds beyond what those propagation rules achieve alone. Eleven higher-dimensional upper bounds meet the stored lower bounds, giving 30 settled cells across dimensions three and four. These observations concern the repository snapshot and the published arc maxima. [All inputs and resulting bounds](plane_bounds_9.json) · [Reproduction script](plane_bounds.py)

To compare the reach of small-coordinate replacement with unrestricted checks, the native sieve tests all possible individual linear forms against the words that need the maximum increment. For two or three appended checks it combines the surviving forms using 256-word bit masks, then evaluates every remaining deficient word exactly before accepting. The log records sampling and node limits for each trial. A different experiment glues pairs of code blocks along a shared message quotient. Its weight histograms give the exact expected number of forbidden projective words under a uniformly random invertible identification. Rank-one updates of that identification preserve a hyperplane and search nearby alignments. [Unrestricted linear checks](global_checks.py) · [Quotient gluing](glue_search.py) · [Rank-one search](glue_descent.cpp)

## Reusing improved codes as parents

The quaternary dimension-ten family now reaches **[87,10,53], [88,10,54], [89,10,55] and [90,10,56]**. The length-88 construction uses a quotient of a public [93,11,56]. Lengths 89 and 90 both descend from our length-87 matrix. For length 89, remove coordinate 87 and append three linear checks. For length 90, first puncture coordinate 87, then compute the Hermitian Gram space of the punctured matrix. The optimization keeps 80 original positions and appends ten columns. Exhaustive enumeration gives 8,064 minimum words at length 89 and 16,812 at length 90. Each distance improves the strongest checked lower bound by one. [Length-88 recipe](field_quotient_4_93_11_6_3_10_10_0_220_20000000_inner5_nodes30000_sample1800_batch.json) · [Length-89 recipe](global_checks_4_all_6_0_0_1024_500000_5000000.json) · [Length-90 recipe](edited_quotient_4_87_10_puncture_9_5_4_500_80_12000_20000000.json) · [Quaternary certificates](field_cells_4.json)

Three further parameter cells improved. Arhan Canli's quaternary [153,10,99], distributed in Chen's directory, gives **[154,10,100]** with 3,672 minimum words. Grassl and Han's ternary [94,15,48] gives **[92,14,48]** with 32,526 minimum words using a sparse dual-check support. Deleting three collinear generator columns of the binary [200,18,83] gives **[197,18,81]** with 1,468 minimum words. Every binary message either vanishes on that entire line or has weight two there. Applying the same operation at length 201 also strengthens the previously counted binary length-198 cell to **[198,18,82]** with 3,489 minimum words. This checkpoint covers **95 distinct improved cells** across 49 binary, 14 ternary, 14 quaternary and 18 octary parameter pairs. [Chen parent search](field_quotient_4_all_4_2_8_10_0_40_20000000_batch.json) · [Ternary edit](dual_clusters_3_94_15_5_350000_500_40_24_20000000_inner4_nodes20000_sample600_batch.json) · [Binary edits](projective_lines_2_16_20000000.json)

The native incidence allocator branches on the multiplicity of a prospective column and checks the capacity of each projective hyperplane. Reports give the node limit, selected subspaces and candidate matrices. Earlier reports named the allocation-call counter `milp_calls` for both solvers. A nonzero `incidence_nodes` count identifies the native solver in those reports. Parent rows for the certified edits are also archived by SHA-256 so that later catalog updates preserve exact replay. [Coordinate edit and Gram search](edited_quotient.py) · [Allocation controls](incidence_allocate.py) · [Parent archive](parent_archive.py)

```powershell
$p='experiments/quadratic_sections'
g++ -O3 -march=native -std=c++17 -shared -static "$p/incidence_allocate.cpp" -o "$p/incidence_allocate.dll"
.venv/Scripts/python.exe "$p/edited_quotient.py" --q 4 --parent 87 10 --mode puncture --positions 9 --solver "$p/projective_spaces.exe" --allocator "$p/incidence_allocate.dll"
```

## Optimizing short extensions with additive characters

Seven further cells raised the count to **102 distinct improved parameter cells** across 49 binary, 18 ternary, 15 quaternary, 2 quinary and 18 octary cells. The new ternary dimension-12 family began with a public [95,12,51] matrix. Revising its last five coordinate directions gave **[92,12,49]**. A sparse dual check then yielded **[93,12,50]**, and puncturing before recomputing a quotient gave **[94,12,51]**. Their minimum-word counts are 4,656, 6,444 and 10,458. Each has a separate construction and improves its strongest checked lower bound by one. [Initial quotient](field_quotient_3_all_6_3_9_10_0_48_20000000_inner5_nodes6000_sample480_batch.json) · [Sparse check](dual_clusters_3_92_12_6_500000_800_64_24_20000000_inner5_nodes22000_sample1200_batch.json) · [Coordinate-first edit](edited_quotient_3_93_12_puncture_18_6_4_1000_100_12000_20000000.json)

For a target distance, assign each projective message the triangular cost of its weight deficit. To replace a single check, temporarily remove it and let each message's remaining deficit be its weight in the optimization. The best column minimizes the total weight of messages on its zero hyperplane. A Fourier transform computes that quantity for every possible check in one pass. Extend each message's weight to all its nonzero scalar multiples. At the frequency corresponding to column $v$, the transform is $q$ times the projective weight perpendicular to $v$, minus the total projective weight. This follows by summing an additive character over the multiples of one field element. The implementation uses an AVX-512 Walsh transform in characteristic two, integer Eisenstein arithmetic in characteristic three, and modular transforms for GF(5) and GF(7). Small exhaustive controls compare the chosen column with every possible individual replacement over seven fields. Each column update is exact for the fixed remaining checks. The joint search has a finite iteration budget. [Native implementation](fourier_checks.hpp) · [Search and controls](fourier_checks.py)

| Field | Verified code | Previous checked floor | Minimum words | Winning edit |
|---|---|---:|---:|---|
| GF(3) | [98,12,52] | 51 | 2,572 | Append six checks to [92,12,49]. Eight updates resolved all 9,870 deficient projective words. |
| GF(4) | [132,10,87] | 86 | 9,360 | Replace the final three columns of [130,10,86] with five checks. |
| GF(5) | [77,8,52] | 51 | 1,284 | Append five checks to the public [72,8,50] quasicyclic code. |
| GF(5) | [78,8,53] | 52 | 2,688 | Append six checks to the same parent. |

Each comparison includes Grassl, MinT, Chen's listings with elementary derivations, and repository evidence. The GF(5) comparison also caught a separate [83,9,54] witness that matches a bound already implied by Chen's directory. Independent Python and C enumeration verifies each of the four improvements. [Ternary generator and spectrum](ternary_completion_cells.json) · [Quaternary generator and spectrum](field_cells_4.json) · [Quinary generators and spectra](field_cells_5.json) · [Published GF(5) parent](https://www.codetables.de/BKLC/BKLC.php?q=5&n=72&k=8)

```powershell
$p='experiments/quadratic_sections'
g++ -O3 -march=native -fopenmp -std=c++17 "$p/projective_lines.cpp" -o "$p/fourier_all.exe"
.venv/Scripts/python.exe "$p/fourier_checks.py" --solver "$p/fourier_all.exe" --all-controls --q 5 --parent 72 8 --depth 5 --random 2 --tail 2 7 --steps 28 --messages 2500000
```

## Distance five from parity-check geometry

On the high-rate side, a parity-check matrix with every four columns independent gives distance at least five. Two published seeds are particularly close to the next snapshot gap. The ternary parabola $x\mapsto(1,x,x^2)$ over GF(27) has 27 points in rank seven. The quaternary inverse-square graph $x\mapsto(x,x^{-2})$ over GF(64) has 21 projective points in rank six. Both admit a transitive action on their points, by parameter translation in the first case and nonzero scaling in the second. Removing up to seven seed points and adding one more than the number removed cannot enlarge either seed. The exact search fixes one removed seed point by transitivity. It lists every outside point freed by each deletion set, then checks every compatible extension until the branch cannot reach the target size. An independent secant-collision check verifies any emitted set. This conclusion applies to the specified neighborhoods around these two matrices. [Published constructions](https://doi.org/10.1007/s10801-025-01383-w) · [Exact exchange search](four_exchange.hpp) · [Ternary seven-deletion certificate](four_exchange_3_7_2500000.json) · [Quaternary seven-deletion certificate](four_exchange_4_7_2500000.json)

The largest cap in PG(3,7) has 50 points. A seven-ary code of redundancy four and distance four would require every three parity-check columns to be independent, so eight snapshot gaps at lengths 51 through 58 are impossible. Propagating the cap bound tightens the snapshot upper distance at 32 cells including those eight. These upper bounds are tracked separately from constructive improvements. [Cap theorem 1.6](https://cage.ugent.be/geometry/Files/173/planessolids.pdf) · [Exact cells and proof inputs](check_space_bounds_7.json)

Lu and Yang's October 2026 preprint gives a stronger intersection bound for the quaternary seed. Any 22-point set shares at most 12 points with it, so at least nine deletions are necessary. Our independent quaternary enumeration through seven deletions falls inside that published result. Our ternary eight-deletion search examined all 657,800 anchored deletion sets and ruled out gaining one point there. [Lu and Yang, Proposition 7.1](https://arxiv.org/abs/2610.03272) · [Ternary eight-deletion search](four_exchange_3_8_3500000.json)

One further Fourier edit produced **[99,12,53]** over GF(3) with 3,582 minimum words, giving **103** distinct improved parameter cells. Puncture the final coordinate of [94,12,51], then add six checks. Seven column updates resolved the deficits of 5,229 projective words. The six checks span five dimensions. The earlier six-check edit producing [98,12,52] spans all six, so an ambient search restricted to rank five would miss that particular extension. The campaign index takes the best verified distance for each field, length and dimension across the stored comparisons and points to a generator and its digest. [Length-99 recipe](fourier_checks_3_94_12_6_3_5_9_48_2500000_2.json) · [Index of certified improvements](campaign_index.json) · [Index generator](campaign_index.py)

The search-side Chen cache retains each literal listing so that the comparison can be reproduced as the public database changes. A listing must have positive dimension and distance and meet the Singleton bound to supply a mathematical lower bound. The snapshot contains five malformed entries by this criterion, ternary listings 38, 71 and 134, seven-ary listing 34, and nine-ary listing 63. [Directory parser and propagation](directory_bounds.py)

## Reusing near misses

At the 06:17 Eastern checkpoint the index held **114 distinct improved parameter cells** across these experiments, including the octary Gabor family. The counts were 49 binary, 22 ternary, 22 quaternary, three quinary and 18 octary. This index has its own scope within the larger multi-agent campaign. The ternary additions include **[97,12,52]**, **[100,11,55]** and **[101,11,56]**. The quinary **[81,8,55]** has 2,212 minimum words. Python and an independent C program enumerated each row space to verify the distance and multiplicity. [Indexed matrices and comparison sources](campaign_index.json) · [Ternary verification](ternary_completion_cells.json) · [Quinary verification](field_cells_5.json)

The quaternary length-140 trial missed its target with a total deficit penalty of two. Keeping its checks and solving fresh extension problems at lengths 142, 144 and 146 gave **[142,10,92]**, **[144,10,93]** and **[146,10,94]**. A second near miss at length 137 gave **[140,10,91]**. Each clears the checked lower bound by one. The original and added columns can be replayed from a hashed parent. [Bridge experiment](fourier_checks_bridge_4_28_6_20_2500000_3.json) · [Generator matrices and independent checks](field_cells_4.json)

Joint updates also work when single-column search stalls. For two replacement columns, a deficient word can vanish on either hyperplane or their intersection. Fourier transforms score the individual hyperplanes. Summing over the projective pencil gives the intersection term exactly. On large spaces the solver shortlists pencils, then compares column pairs within each selected pencil. On small controls the selected pair attained the exhaustive optimum over each of the seven fields. The length-97 ternary run cleared a previous penalty of 18 in 23 updates. There is prior work on framing linear-code extension as a covering problem. The experiment here tests the transform, joint-update and near-miss search strategies. [Joint update](fourier_pairs.hpp) · [Length-97 trial](fourier_checks_resume_3_28_40_11507_paired.json) · [Earlier covering formulation](https://www.mathe2.uni-bayreuth.de/axel/update_2006.pdf)

In PG(4,9) the Singer group has order 7,381. Its subgroup of order 11 gives 671 orbits, each independently admissible as a distance-five check set under the incremental dependency test. Fixing one orbit and testing all 670 companions ruled out a union of two such orbits. Multiplication by the full Singer group is transitive on the 671 orbits, so fixing the first one loses no pairs. A diagonal symmetry of order four produced a 20-point rank-five seed. [Order-11 run](four_orbits_9_5_extension5order11_90_20261207.json) · [Order-four seed](four_orbits_9_5_diagonal4_90_20261207.json) · [Group actions](four_orbits.py)

## Distance-optimal two-error-correcting codes

**[20,15,5] over GF(7)** has a parity-check matrix formed from four orbits of length five. The action multiplies the first four coordinates, identified with GF(7⁴), by an element of order five and fixes the last coordinate. Removing the final parity-check column shortens the code to **[19,14,5]**. A cyclic permutation of five coordinates in PG(4,9) gave **[21,16,5] over GF(9)**. Grassl and MinT listed distance four for each parameter pair. The supplied matrices attain the upper bound of five. If distance six were possible, any five parity-check columns would be independent. Quotient by the span of any three columns. The other columns would occupy distinct projective directions in a two-dimensional space, of which there are only q+1. Each of the three codes has n−3 > q+1. [GF(7) orbits](four_orbits_7_5_extension4order5_90_20261207.json) · [GF(9) orbits](four_orbits_9_5_cycle5_115_20261207_target23.json) · [GF(7) certificates](four_high_cells_7.json) · [GF(9) certificate](four_high_cells_9.json)

The C decoder maps every error of weight at most two to its syndrome and verifies that no two use the same entry. For GF(7) at length 20 this requires 6,961 occupied entries among 16,807 syndromes. The GF(9) length-21 code uses 13,609 among 59,049. Each received word is corrected by one syndrome lookup after the five check symbols have been computed. Tests exhausted all correctable error patterns around a nonzero codeword at each length. By linearity the result holds around every codeword. Independently, the MacWilliams identity applied to the small row space of the parity-check matrix gives the exact full spectrum. Counting equal syndromes of disjoint errors of weights two and three gives the same minimum multiplicities of 6,750, 9,036 and 13,280 at lengths 19, 20 and 21. Each weight-five word is counted ten times by this split. [Decoder and independent count](small_syndrome.c) · [Reproduction and exhaustive decoder tests](four_high_cells.py)

```powershell
$p='experiments/quadratic_sections'
gcc -O3 -march=native -std=c11 -Wall -Wextra -Werror "$p/small_syndrome.c" -o "$p/small_syndrome.exe"
$w=(Get-Content "$p/four_high_cells_7.json" -Raw | ConvertFrom-Json).cells | Where-Object n -eq 20
(@('20') + @($w.check_rows) + @('13000000000000000000')) | & "$p/small_syndrome.exe" 7
```

The strengthened ternary **[98,12,53]** has 5,940 minimum words and clears the checked lower bound by two. Starting with the nine checks that gave [97,12,52], the search allowed one additional coordinate and moved a pair of checks together. One paired update attained 53. [Paired trial and generator](fourier_checks_bridge_3_12_3_18_2500000_1_relax_paired.json) · [Independent distance and comparison](ternary_completion_cells.json)

A different multi-column move adds a rank-one matrix to the current tail. For a fixed left factor h, words perpendicular to h keep their weight. Every other word forbids a Hamming ball of right factors. A separable minimum-distance transform over the q-ary cube tests all right factors simultaneously for each h. On 336 near misses the first pass tested 7,054 eligible left factors across seven fields with no new witness. Brute-force controls compare eligibility and existence against every pair of factors on small examples. [Search and controls](rank_one_tail.py) · [Native transform](rank_one_tail.hpp)

The first eight checked length-21 matrices over GF(9) have eight distinct full dual weight distributions. This proves pairwise inequivalence under coordinate permutations, nonzero coordinate rescalings and field automorphisms. With the radius-two decoder, precisely ten times the number of minimum words gives the number of weight-three errors that decode to a wrong codeword. In the first eight witnesses that count ranges from 126,800 to 132,800 among the 680,960 possible weight-three errors. The other triples report that no codeword lies within radius two. The five rows of any of these parity-check matrices also generate an orthogonal array: five independent uniform GF(9) inputs give 21 outputs, any four of which are independent and uniform. The map to four specified coordinates has rank four and every four-tuple has nine preimages. [Eight verified representatives](four_classes_9_21.json) · [Class and decoder comparison](four_classes.py)

The quaternary 21-point sets in PG(5,4) include at least two inequivalent examples. The published inverse-square construction has 189 words of weight 12 in the row space of its parity-check matrix. The order-three diagonal construction has 216. Both were checked by exhaustive enumeration. The rigidity result for the inverse-square seed therefore does not by itself settle the other seed's exchange neighborhoods. [Compared spectra](four_spectra_4_988d82f20ea6b29a.json) · [Order-three seed](four_orbits_4_6_diagonal3_350_20261207_target22.json)

For the rank-two unipotent involution in PG(4,8), every two-point orbit has a secant meeting the projective image line of the nilpotent part at a point. Two selected pairs must meet that line in distinct points, so at most nine pairs fit. The fixed plane supports at most three selected points. With all nine pairs, a selected fixed point on the image line is impossible. If two fixed points off that line were selected, their secant in the fixed plane would meet the image line and hence one of the nine pair secants. Thus this involution permits at most 19 points in a 4-general invariant set. [Action and sampled set](four_orbits_8_5_unipotent2pairs_900_34803_target21.json)

By 06:53 Eastern the verified index reached **127 distinct improved parameter cells** across seven fields. A scan of the experiment outputs recovered the binary **[207,22,80]** and its punctured **[206,22,79]**, as well as the quaternary **[190,13,119]**. The latter has 5,418 minimum words. Fourier extensions from a campaign ternary parent added **[214,13,121]** and **[215,13,122]**. All five distances and multiplicities were rechecked independently. The index retains the strongest witness per field, length and dimension. [Binary verification](field_cells_2.json) · [Quaternary verification](field_cells_4.json) · [Ternary verification](ternary_completion_cells.json) · [Full index](campaign_index.json)

Three searches also tested whether allowing temporary dependencies helps the high-rate construction. One minimizes the number of coplanar quadruples in a fixed-size set. A second removes coordinates meeting every violated quadruple and exactly searches for compatible replacements within a node budget. A third restricts the points to monomial graphs over a quadratic extension, then searches for an independent set in the resulting hypergraph of dependent triples and quadruples. The first bounded replacement pass tested 17,488 deletion masks across five fields and found no witness at its requested lengths. [Quadruple repair](four_repair.hpp) · [Hitting-set repair](four_fix_masks.py) · [Monomial graphs](four_graphs.py) · [Hypergraph search](four_hypergraph.cpp)

Sampling the cyclic symmetries at length 21 gave 70 distinct GF(9) point sets with **11 distinct weight distributions**. Among these verified representatives, the smallest minimum-word count was **12,408**. For that matrix the radius-two decoder miscorrects 124,080 of the 680,960 equally likely weight-three error patterns, about 18.22%. All 13,609 patterns up through weight two decode correctly. The first representative in the file has this minimum-word count and includes the generator and parity-check matrices. [Compared matrices and complete spectra](four_classes_9_21_6b0f155726ff7bd0.json)
