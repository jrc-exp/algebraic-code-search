"""Independent GF(8)/GF(9) distance proof by parity-check column dependence."""
import argparse
from hashlib import sha256
from itertools import combinations, islice
import json
from math import comb
from pathlib import Path
import time

import numpy as np
import pyopencl as cl

HERE = Path(__file__).resolve().parent
KERNEL = HERE / "support.cl"


class Field:
    def __init__(self, q):
        if q not in (8, 9):
            raise ValueError("supported field orders are 8 and 9")
        self.q = q
        self.p = 2 if q == 8 else 3
        self.sub = [[self.subtract(a, b) for b in range(q)] for a in range(q)]
        self.mul = [[self.product(a, b) for b in range(q)] for a in range(q)]
        self.inv = [0] + [row.index(1) for row in self.mul[1:]]

    def subtract(self, a, b):
        if self.q == 8:
            return a ^ b
        return (a-b) % 3 + 3*((a//3-b//3) % 3)

    def product(self, a, b):
        if self.q == 8:
            value = 0
            while b:
                if b & 1:
                    value ^= a
                a <<= 1
                if a & 8:
                    a ^= 11
                b >>= 1
            return value
        u, v = a % 3, a // 3
        x, y = b % 3, b // 3
        return (u*x+v*y) % 3 + 3*((u*y+v*x+v*y) % 3)

    def nullspace(self, rows, n):
        a = [list(row) for row in rows]
        pivots = []
        for col in range(n):
            j = len(pivots)
            hit = next((i for i in range(j, len(a)) if a[i][col]), None)
            if hit is None:
                continue
            a[j], a[hit] = a[hit], a[j]
            a[j] = [self.mul[self.inv[a[j][col]]][x] for x in a[j]]
            for i, row in enumerate(a):
                if i != j and row[col]:
                    scaled = self.mul[row[col]]
                    a[i] = [self.sub[x][scaled[y]] for x, y in zip(row, a[j])]
            pivots.append(col)
        kernel = []
        for free in sorted(set(range(n))-set(pivots)):
            v = [0]*n
            v[free] = 1
            for i, p in enumerate(pivots):
                v[p] = self.sub[0][a[i][free]]
            kernel.append(v)
        return kernel

    def orthogonal(self, v, rows):
        for row in rows:
            total = 0
            for a, b in zip(v, row, strict=True):
                total = self.sub[total][self.mul[a][b]]
            if total:
                return False
        return True


def digits(raw, n, q):
    v = list(map(int, raw))
    if len(v) != n or any(x < 0 or x >= q for x in v):
        raise ValueError("invalid field digit or row length")
    return v


def digest(rows, q):
    text = "\n".join("".join(map(str, row)) for row in rows)
    return sha256(f"{q}|{len(rows[0])}|{len(rows)}|\n{text}".encode()).hexdigest()


def matrix(record):
    q, n, k = (record[key] for key in ("q", "n", "k"))
    if not 1 <= k <= n or len(record["rows"]) != k:
        raise ValueError("matrix dimensions disagree")
    field = Field(q)
    g = [digits(row, n, q) for row in record["rows"]]
    h = field.nullspace(g, n)
    if len(h) != n-k or any(not field.orthogonal(row, g) for row in h):
        raise ValueError("rank or parity-check construction failed")
    return field, g, h


def rotation(field, g, h):
    # Verify the actual semilinear automorphism on every generator row.
    power = list(range(field.q))
    for exp in range(3 if field.q == 8 else 2):
        for wrap in range(1, field.q):
            if all(field.orthogonal([field.mul[wrap][power[row[-1]]]] +
                                    [power[x] for x in row[:-1]], h) for row in g):
                return dict(frobenius_exponent=exp, wrap=wrap)
        power = [field.mul[x][x] if field.p == 2 else field.mul[x][field.mul[x][x]] for x in power]
    return None


def counterexample(field, h, support, n):
    restricted = [[row[i] for i in support] for row in h]
    relations = field.nullspace(restricted, len(support))
    if not relations:
        raise RuntimeError("GPU dependence did not replay on CPU")
    w = [0]*n
    for i, x in zip(support, relations[0], strict=True):
        w[i] = x
    if not any(w) or not field.orthogonal(w, h):
        raise RuntimeError("invalid counterexample")
    return "".join(map(str, w))


class GPU:
    def __init__(self):
        devices = [d for p in cl.get_platforms() for d in p.get_devices()
                   if d.type & cl.device_type.GPU]
        if not devices:
            raise RuntimeError("no OpenCL GPU found")
        self.device = devices[0]
        self.ctx = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)

    def search(self, field, h, n, size, end, anchored, batch, duty, checkpoint=None, deadline=None):
        width = size-2
        anchors = (0,) if anchored else ()
        pool = range(len(anchors), end-2)
        width_free = width-len(anchors)
        state = checkpoint.state if checkpoint else {}
        finished = state.get("prefixes_done", 0)
        choices = combinations_from(pool, width_free, finished)
        source = KERNEL.read_text()
        program = cl.Program(self.ctx, source).build(options=[
            f"-DR={len(h)}", f"-DP={width}", f"-DQ={field.q}", f"-DEND={end}"])
        kernel = program.pairs
        flags = cl.mem_flags
        def readonly(data):
            a = np.ascontiguousarray(data, dtype=np.uint8)
            return cl.Buffer(self.ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=a)
        constants = [readonly(np.array(h).T), readonly(field.sub), readonly(field.mul), readonly(field.inv)]
        total = state.get("checked_supports", 0)
        gpu_seconds = state.get("gpu_seconds", 0.0)
        next_save = time.monotonic()+30
        while chunk := list(islice(choices, batch)):
            prefixes = [anchors+c for c in chunk]
            buf = readonly(prefixes if width else [0])
            count = np.empty(len(chunk), np.uint32)
            bad = np.empty(len(chunk), np.int32)
            out = [cl.Buffer(self.ctx, flags.WRITE_ONLY, a.nbytes) for a in (count, bad)]
            event = kernel(self.queue, (len(chunk),), None, buf, *constants, *out)
            cl.enqueue_copy(self.queue, count, out[0])
            cl.enqueue_copy(self.queue, bad, out[1]).wait()
            elapsed = (event.profile.end-event.profile.start)*1e-9
            gpu_seconds += elapsed
            total += int(count.sum(dtype=np.uint64))
            hits = np.flatnonzero(bad >= 0)
            if hits.size:
                i = int(hits[0])
                support = prefixes[i] + divmod(int(bad[i]), end)
                return total, gpu_seconds, counterexample(field, h, support, n), False
            time.sleep(elapsed*(1/duty-1))
            finished += len(chunk)
            now = time.monotonic()
            pause = deadline is not None and now >= deadline and finished < comb(len(pool), width_free)
            if checkpoint and (pause or now >= next_save):
                checkpoint.write(finished, total, gpu_seconds)
                next_save = now+30
            if pause:
                return total, gpu_seconds, None, True
        return total, gpu_seconds, None, False


def combinations_from(pool, width, offset):
    """Seek to a lexicographic combination without visiting earlier prefixes."""
    if not offset:
        yield from combinations(pool, width)
        return
    possibilities = comb(len(pool), width)
    if not 0 <= offset <= possibilities:
        raise ValueError("checkpoint prefix outside search")
    if offset == possibilities:
        return
    chosen = []
    start = pool.start
    for left in range(width-1, -1, -1):
        for x in range(start, pool.stop-left):
            block = comb(pool.stop-x-1, left)
            if offset < block:
                chosen.append(x)
                start = x+1
                break
            offset -= block
    yield tuple(chosen)
    for i in reversed(range(width)):
        for suffix in combinations(range(chosen[i]+1, pool.stop), width-i):
            yield tuple(chosen[:i])+suffix


class Checkpoint:
    def __init__(self, folder, identity):
        key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder/f"{key}.json"
        self.state = {}
        self.identity = identity
        if self.path.exists():
            data = json.loads(self.path.read_text())
            state = data["state"]
            checksum = sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
            if data["identity"] != identity or checksum != data["checksum"]:
                raise ValueError("checkpoint identity or checksum mismatch")
            self.state = state

    def write(self, finished, total, gpu_seconds):
        self.state = dict(prefixes_done=finished, checked_supports=total, gpu_seconds=gpu_seconds)
        checksum = sha256(json.dumps(self.state, sort_keys=True).encode()).hexdigest()
        data = dict(identity=self.identity, state=self.state, checksum=checksum)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1)+"\n")
        tmp.replace(self.path)


def prove(record, gpu, limit=50_000_000, batch=2048, duty=0.15, use_rotation=True,
          resume_dir=None, seconds=None):
    field, g, h = matrix(record)
    n, k, d = (record[key] for key in ("n", "k", "d"))
    if not 1 <= d <= n or n > 255 or limit < 0 or batch < 1 or not 0 < duty <= 1:
        raise ValueError("invalid target, budget, batch size or duty fraction (n <= 255 required)")
    if seconds is not None and (resume_dir is None or seconds <= 0):
        raise ValueError("a timed run needs a positive duration and a checkpoint directory")
    size = d-1
    start = time.perf_counter()
    rot = rotation(field, g, h) if use_rotation and 3 <= size <= len(h) else None
    end = n-(n+size-1)//size+1 if rot else n
    expected = comb(end-1, size-1) if rot else comb(n, size)
    result = dict(q=field.q, n=n, k=k, d=d, matrix_sha256=digest(g, field.q),
                  threshold=size, rotation=rot, expected_supports=expected,
                  device=gpu.device.name, driver=gpu.device.driver_version,
                  program_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  kernel_sha256=sha256(KERNEL.read_bytes()).hexdigest())
    word = record.get("lightest_word_found")
    if word:
        v = digits(word, n, field.q)
        if not any(v) or not field.orthogonal(v, h):
            raise ValueError("supplied witness is not a nonzero codeword")
        weight = sum(bool(x) for x in v)
        if weight < d:
            return dict(result, status="REFUTED", counterexample=word)
        if weight == d:
            result["attaining_word"] = word
    if size > len(h):
        return dict(result, status="REFUTED", counterexample=counterexample(field, h, range(size), n))
    if expected > limit:
        return dict(result, status="DEFERRED")
    deadline = time.monotonic()+seconds if seconds is not None else None
    checkpoint = Checkpoint(resume_dir, result) if resume_dir is not None else None
    gpu_time = 0.0
    bad = None
    if size <= 1:
        checked = expected
        if size and (i := next((i for i in range(n) if all(row[i]==0 for row in h)), None)) is not None:
            bad = counterexample(field, h, [i], n)
    else:
        checked, gpu_time, bad, partial = gpu.search(field, h, n, size, end, bool(rot), batch, duty,
                                                      checkpoint, deadline)
        if partial:
            return dict(result, status="PARTIAL", checked_supports=checked, gpu_seconds=gpu_time,
                        wall_seconds=time.perf_counter()-start, prefixes_done=checkpoint.state["prefixes_done"])
    result.update(checked_supports=checked, gpu_seconds=gpu_time, wall_seconds=time.perf_counter()-start)
    if bad:
        return dict(result, status="REFUTED", counterexample=bad)
    if checked != expected:
        raise RuntimeError(f"incomplete coverage {checked}/{expected}")
    return dict(result, status="PASS", distance_exact="attaining_word" in result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    for key in ("n", "k", "d"):
        parser.add_argument("--"+key, type=int, required=True)
    parser.add_argument("--limit", type=int, default=50_000_000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--duty", type=float, default=0.15)
    parser.add_argument("--no-rotation", action="store_true")
    parser.add_argument("--resume-dir", type=Path, help="atomic checkpoints every 30 seconds and at timed pauses")
    parser.add_argument("--seconds", type=float, help="pause after this many seconds during the search")
    args = parser.parse_args()
    data = json.loads(args.catalog.read_text(encoding="utf-8-sig"))
    matches = [r for r in data if (r["n"], r["k"], r["d"]) == (args.n, args.k, args.d)]
    if len(matches) != 1:
        parser.error(f"expected one matching matrix, found {len(matches)}")
    print(json.dumps(prove(matches[0], GPU(), args.limit, args.batch, args.duty,
                           not args.no_rotation, args.resume_dir, args.seconds), indent=2))
