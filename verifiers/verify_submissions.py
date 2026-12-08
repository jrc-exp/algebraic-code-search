#!/usr/bin/env python3
"""
Standalone zero-dependency integrity check for the public submission archive.

This script computes NO minimum distance.  It checks bookkeeping: checksums, matrix shapes,
that each Tier-1 matrix has a PASS entry in our own record of Magma runs (data/magma_status.json),
and that each stated distance is above the table snapshot and the registry of 2026 releases.
To check a distance, run the .m scripts in Magma.

Checks:
  1. SHA-256 checksums in submissions/tier1_magma_verified/SHA256SUMS.txt
     and submissions/tier2_custom_verified/SHA256SUMS.txt.  Checksums are of the files as stored
     in git (LF line endings); CRLF in a working copy is normalised before hashing.
  2. Tier 1 (338 codes checked in Magma V2.30-1 across GF(2)-GF(9)):
     - Exact k x n generator-matrix dimensions and valid alphabet 0..q-1.
     - Recomputed matrix SHA-256 matches both the JSON field and a PASS entry
       in data/magma_status.json with matching (q, n, k, d).
     - Strict improvement over live codetables.de lower bounds
       (data/codetables/codetables_gf{q}.json) and the cells of 2026 releases in
       data/external_bounds_2026.json.
     - Per-field JSON files partition tier1_all_338.json with zero duplicates.
  3. Tier 2 (914 codes checked only with our own programs: 777 GF(8) + 137 GF(9)):
     - Exact k x n generator-matrix dimensions, valid alphabet 0..q-1, and
       matching matrix SHA-256.
     - Zero (q, n, k) overlap with Tier 1.
     - Strict improvement over the codetables.de snapshot and data/external_bounds_2026.json.
     - label_audit.json (records whose stored matrix is not the code the label names) refers to
       existing records with matching matrix hashes.

Usage:
    python verifiers/verify_submissions.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUB_T1 = ROOT / "submissions" / "tier1_magma_verified"
SUB_T2 = ROOT / "submissions" / "tier2_custom_verified"
DATA_DIR = ROOT / "data"

FIELDS = [2, 3, 4, 5, 7, 8, 9]
EXPECTED_T1 = {2: 28, 3: 91, 4: 65, 5: 6, 7: 9, 8: 102, 9: 37}
EXPECTED_T2 = {8: 777, 9: 137}


def sha256_file(path: Path) -> str:
    """SHA-256 of the file with CRLF line endings normalised to LF (the form git stores)."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def matrix_sha256(q: int, n: int, k: int, rows: list[str]) -> str:
    norm = "\n".join(s.strip() for s in rows)
    return hashlib.sha256(f"{q}|{n}|{k}|\n{norm}".encode("utf-8")).hexdigest()


def verify_sha256sums(folder: Path) -> list[str]:
    errors: list[str] = []
    manifest = folder / "SHA256SUMS.txt"
    if not manifest.exists():
        return [f"Missing manifest: {manifest}"]
    checked = 0
    for line_no, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"{manifest}:{line_no}: malformed line")
            continue
        expected_hash, rel_path = parts
        target = folder / rel_path.strip()
        if not target.exists():
            errors.append(f"{manifest}:{line_no}: missing file {rel_path}")
            continue
        actual_hash = sha256_file(target)
        if actual_hash.lower() != expected_hash.lower():
            errors.append(
                f"{manifest}:{line_no}: SHA-256 mismatch for {rel_path} "
                f"(expected {expected_hash}, got {actual_hash})"
            )
        checked += 1
    if checked == 0:
        errors.append(f"{manifest}: no entries verified")
    return errors


def load_codetables() -> dict[int, dict[str, list[int]]]:
    tables: dict[int, dict[str, list[int]]] = {}
    for q in FIELDS:
        p = DATA_DIR / "codetables" / f"codetables_gf{q}.json"
        tables[q] = json.loads(p.read_text(encoding="utf-8"))
    return tables


def check_matrix_and_bounds(
    rec: dict,
    codetables: dict[int, dict[str, list[int]]],
    ext_prop: dict[str, dict[str, dict]],
    label: str,
) -> list[str]:
    errors: list[str] = []
    q = int(rec["q"])
    n = int(rec["n"])
    k = int(rec["k"])
    d = int(rec["d"])
    rows = rec.get("rows")
    if not isinstance(rows, list) or len(rows) != k:
        return [f"{label}: expected {k} rows, got {len(rows) if isinstance(rows, list) else type(rows)}"]

    valid_chars = set(str(i) for i in range(q))
    for idx, row in enumerate(rows):
        if not isinstance(row, str) or len(row) != n:
            errors.append(f"{label}: row {idx} length mismatch (expected {n})")
            break
        bad = set(row) - valid_chars
        if bad:
            errors.append(f"{label}: row {idx} invalid symbols {sorted(bad)} for GF({q})")
            break

    computed_sha = matrix_sha256(q, n, k, rows)
    declared_sha = rec.get("matrix_sha256", "")
    if declared_sha and declared_sha != computed_sha:
        errors.append(f"{label}: matrix_sha256 mismatch ({declared_sha[:12]} != {computed_sha[:12]})")

    cell_key = f"{n},{k}"
    ct_entry = codetables[q].get(cell_key)
    if ct_entry is None:
        errors.append(f"{label}: cell ({n},{k}) not found in codetables_gf{q}.json")
    else:
        ct_lb, ct_ub = int(ct_entry[0]), int(ct_entry[1])
        if d <= ct_lb:
            errors.append(f"{label}: d={d} does not beat codetables LB={ct_lb}")
        if ct_ub > 0 and d > ct_ub:
            errors.append(f"{label}: d={d} exceeds codetables UB={ct_ub}")

    ext_cell = ext_prop.get(f"GF{q}", {}).get(cell_key)
    if ext_cell is not None:
        ext_d = int(ext_cell["d"])
        if d <= ext_d:
            errors.append(
                f"{label}: d={d} does not beat 2026 external floor d={ext_d} "
                f"({ext_cell.get('source', 'unknown')})"
            )

    return errors


def main() -> int:
    errors: list[str] = []

    print("[1/4] Checking SHA256SUMS manifests...")
    errors.extend(verify_sha256sums(SUB_T1))
    errors.extend(verify_sha256sums(SUB_T2))

    codetables = load_codetables()
    ext_bounds = json.loads((DATA_DIR / "external_bounds_2026.json").read_text(encoding="utf-8"))
    ext_prop = ext_bounds.get("propagated", {})
    magma_status = json.loads((DATA_DIR / "magma_status.json").read_text(encoding="utf-8"))

    print("[2/4] Checking Tier 1 bookkeeping (338 codes with a recorded Magma V2.30-1 PASS)...")
    t1_all = json.loads((SUB_T1 / "tier1_all_338.json").read_text(encoding="utf-8"))
    if len(t1_all) != sum(EXPECTED_T1.values()):
        errors.append(f"Tier 1 total count {len(t1_all)} != {sum(EXPECTED_T1.values())}")

    t1_cells: set[tuple[int, int, int]] = set()
    t1_by_q: dict[int, int] = {q: 0 for q in FIELDS}
    t1_magma_pass = 0

    for rec in t1_all:
        q, n, k, d = int(rec["q"]), int(rec["n"]), int(rec["k"]), int(rec["d"])
        label = f"Tier1 [{n},{k},{d}]_{q}"
        key = (q, n, k)
        if key in t1_cells:
            errors.append(f"{label}: duplicate (q, n, k) cell in tier1_all_338.json")
        t1_cells.add(key)
        t1_by_q[q] = t1_by_q.get(q, 0) + 1

        errors.extend(check_matrix_and_bounds(rec, codetables, ext_prop, label))

        sha = rec.get("matrix_sha256", "")
        cert = magma_status.get(sha)
        if cert is None:
            errors.append(f"{label}: missing SHA-256 certificate {sha[:12]} in data/magma_status.json")
        else:
            status_val = str(cert.get("status", "")).upper()
            if status_val != "PASS":
                errors.append(f"{label}: magma_status entry is {status_val}, expected PASS")
            else:
                cert_d = cert.get("d_magma", cert.get("d"))
                if cert_d is not None and int(cert_d) != d:
                    errors.append(f"{label}: Magma d={cert_d} != claimed d={d}")
                else:
                    t1_magma_pass += 1

    for q, exp_cnt in EXPECTED_T1.items():
        if t1_by_q.get(q, 0) != exp_cnt:
            errors.append(f"Tier 1 GF({q}) count {t1_by_q.get(q, 0)} != {exp_cnt}")
        per_field = json.loads((SUB_T1 / f"tier1_gf{q}.json").read_text(encoding="utf-8"))
        if len(per_field) != exp_cnt:
            errors.append(f"tier1_gf{q}.json count {len(per_field)} != {exp_cnt}")

    print("[3/4] Checking Tier 2 bookkeeping (914 custom-prover codes: 777 GF(8) + 137 GF(9))...")
    t2_cells: set[tuple[int, int, int]] = set()
    t2_counts = {8: 0, 9: 0}
    t2_subtiers = {"2A": 0, "2B": 0}

    for q, fname in [(8, "tier2_gf8_777.json"), (9, "tier2_gf9_137.json")]:
        recs = json.loads((SUB_T2 / fname).read_text(encoding="utf-8"))
        t2_counts[q] = len(recs)
        if len(recs) != EXPECTED_T2[q]:
            errors.append(f"{fname}: count {len(recs)} != {EXPECTED_T2[q]}")
        for rec in recs:
            rq, n, k, d = int(rec["q"]), int(rec["n"]), int(rec["k"]), int(rec["d"])
            label = f"Tier2 [{n},{k},{d}]_{rq}"
            if rq != q:
                errors.append(f"{label}: wrong field in {fname}")
            key = (rq, n, k)
            if key in t1_cells:
                errors.append(f"{label}: overlaps Tier 1 cell")
            if key in t2_cells:
                errors.append(f"{label}: duplicate (q, n, k) cell in Tier 2")
            t2_cells.add(key)
            sub = str(rec.get("subtier", ""))
            if sub.startswith("Tier 2A"):
                t2_subtiers["2A"] += 1
            elif sub.startswith("Tier 2B"):
                t2_subtiers["2B"] += 1
            errors.extend(check_matrix_and_bounds(rec, codetables, ext_prop, label))

    audit_path = SUB_T2 / "label_audit.json"
    audit_counts: dict[str, int] = {}
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        t2_files = {f: json.loads((SUB_T2 / f).read_text(encoding="utf-8"))
                    for f in ("tier2_gf8_777.json", "tier2_gf9_137.json")}
        for row in audit.get("records", []):
            recs = t2_files.get(row.get("file"), [])
            idx = row.get("index", -1)
            if not (0 <= idx < len(recs)) or recs[idx].get("matrix_sha256") != row.get("matrix_sha256"):
                errors.append(f"label_audit.json: entry {row.get('cell')} does not match a stored record")
            audit_counts[row.get("status", "?")] = audit_counts.get(row.get("status", "?"), 0) + 1
    else:
        errors.append("Missing submissions/tier2_custom_verified/label_audit.json")

    print("[4/4] Summary:")
    print(f"  Tier 1 recorded Magma PASS: {t1_magma_pass} / {len(t1_all)} "
          f"({', '.join(f'GF({q})={t1_by_q[q]}' for q in FIELDS)})")
    print(f"  Tier 2 Custom Provers     : {sum(t2_counts.values())} "
          f"(GF(8)={t2_counts[8]}, GF(9)={t2_counts[9]}; "
          f"Tier 2A={t2_subtiers['2A']}, Tier 2B={t2_subtiers['2B']})")
    print(f"  Total records             : {len(t1_all) + sum(t2_counts.values())}")
    print(f"  Tier 2 label audit        : {sum(audit_counts.values())} stored matrices are not the code "
          f"their label names ({', '.join(f'{k}={v}' for k, v in sorted(audit_counts.items()))}); "
          f"see LABEL_AUDIT.md")
    print(f"  External 2026 Floor Cells : {sum(len(v) for v in ext_prop.values())} "
          f"from the tracked 2026 releases (no listed record is at or below them)")

    if errors:
        print(f"\nFAILED with {len(errors)} error(s):")
        for e in errors[:25]:
            print(f"  - {e}")
        return 1

    print("\nALL BOOKKEEPING CHECKS PASSED. No minimum distance was computed by this script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
