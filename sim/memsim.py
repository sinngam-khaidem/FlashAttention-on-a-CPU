"""Two level memory simulator (proposal: "Theory verification").

Slow memory is big (it holds Q, K, V, O and, for naive/blocked, the N x N matrix).
Fast memory holds at most M floats. An algorithm only ever sees data it has loaded
into fast memory: the slow arrays are private to Memory, so nothing can be used
without being counted.

    load(name, rows, cols)   slow -> fast, counts floats read
    store(name, rows, cols)  fast -> slow, counts floats written
    alloc(shape)             scratch space in fast memory (no traffic)
    free(*bufs)              gives fast memory back

If the buffers held at one time ever add up to more than M floats, FastMemoryFull is
raised. Temporaries inside a single NumPy expression are not counted; the C code does
those updates in place with a few registers.

The three algorithms are the ones in src/, written against this model:
    naive    row by row: K and V are streamed again for every row of Q. Stores N x N.
    blocked  B x B tiles for both matrix products. Still stores N x N.
    flash    Q blocks of Br rows (outer loop), K/V blocks of Bc rows (inner loop),
             online softmax. Never stores N x N.

Paper bounds (Dao et al. 2022): standard Theta(N d + N^2), flash Theta(N^2 d^2 / M).
"""
import math

import numpy as np


class FastMemoryFull(Exception):
    pass


class Memory:
    def __init__(self, M, **slow):
        self.M = M
        self._slow = {k: np.array(v, dtype=np.float32) for k, v in slow.items()}
        self._live = {}                  # id -> buffer currently in fast memory
        self.used = self.peak = 0
        self.reads = self.writes = 0     # floats moved slow -> fast, fast -> slow

    def _take(self, buf):
        self.used += buf.size
        if self.used > self.M:
            raise FastMemoryFull(f"fast memory would hold {self.used} floats > M = {self.M}")
        self.peak = max(self.peak, self.used)
        self._live[id(buf)] = buf
        return buf

    def alloc(self, *shape, fill=0.0):
        return self._take(np.full(shape, fill, dtype=np.float32))

    def load(self, name, rows, cols=slice(None)):
        buf = self._slow[name][rows, cols].copy()
        self.reads += buf.size
        return self._take(buf)

    def store(self, name, rows, cols, buf):
        self._slow[name][rows, cols] = buf
        self.writes += buf.size

    def free(self, *bufs):
        for b in bufs:
            self.used -= self._live.pop(id(b)).size

    def new_slow(self, name, *shape):    # space in slow memory (no traffic)
        self._slow[name] = np.zeros(shape, dtype=np.float32)

    def result(self, name):              # for checking only, not part of an algorithm
        return self._slow[name].copy()

    @property
    def traffic(self):
        return self.reads + self.writes


def _blocks(n, b):
    for start in range(0, n, b):
        yield slice(start, min(start + b, n))


def _softmax_rows(mem, N):
    """Row softmax of S in slow memory, in place (same steps as the C code).
    If a whole row fits in fast memory: 1 read + 1 write per element. If not: three
    streaming passes (max, sum, normalise): 3 reads + 1 write."""
    if N <= mem.M - mem.used:
        for i in range(N):
            row = mem.load("S", slice(i, i + 1))
            row -= row.max()
            np.exp(row, out=row)
            row /= row.sum()
            mem.store("S", slice(i, i + 1), slice(None), row)
            mem.free(row)
        return
    c = mem.M - mem.used
    for i in range(N):
        r = slice(i, i + 1)
        m = -math.inf
        for cols in _blocks(N, c):
            x = mem.load("S", r, cols); m = max(m, float(x.max())); mem.free(x)
        total = 0.0
        for cols in _blocks(N, c):
            x = mem.load("S", r, cols); total += float(np.exp(x - m).sum()); mem.free(x)
        for cols in _blocks(N, c):
            x = mem.load("S", r, cols)
            x -= m
            np.exp(x, out=x)
            x /= total
            mem.store("S", r, cols, x)
            mem.free(x)


def naive(mem, N, d):
    """src/naive.c: one row of Q at a time against all of K, then softmax, then one
    row of P at a time against all of V. Nothing is reused across rows, so K and V are
    each read N times: traffic about 2 N^2 d, whatever M is."""
    scale = 1.0 / math.sqrt(d)
    mem.new_slow("S", N, N)
    mem.new_slow("O", N, d)
    c = min(N, (mem.M - d) // (d + 1))          # q row + c rows of K + c scores
    for i in range(N):
        r = slice(i, i + 1)
        q = mem.load("Q", r)
        for rows in _blocks(N, c):
            k = mem.load("K", rows)
            s = mem.alloc(1, k.shape[0])
            np.matmul(q, k.T, out=s)
            s *= scale
            mem.store("S", r, rows, s)
            mem.free(k, s)
        mem.free(q)
    _softmax_rows(mem, N)
    for i in range(N):
        r = slice(i, i + 1)
        o = mem.alloc(1, d)
        for rows in _blocks(N, c):              # o row + c probabilities + c rows of V
            p = mem.load("S", r, rows)
            v = mem.load("V", rows)
            o += p @ v
            mem.free(p, v)
        mem.store("O", r, slice(None), o)
        mem.free(o)


def blocked_tile(M, d):
    """Largest B with Q block + K block + score tile = 2 B d + B^2 <= M."""
    return int(math.isqrt(d * d + M) - d)


def blocked(mem, N, d, B=None):
    """src/blocked.c: B x B tiles for QK^T and for PV, keeping one block of Q (or O)
    in fast memory while blocks of K (or V) stream past. Still writes and rereads the
    N x N matrix, so traffic is about 4 N^2 + 2 N^2 d / B: Theta(N d + N^2)."""
    B = min(B or blocked_tile(mem.M, d), N)
    scale = 1.0 / math.sqrt(d)
    mem.new_slow("S", N, N)
    mem.new_slow("O", N, d)
    for ri in _blocks(N, B):
        q = mem.load("Q", ri)
        for rj in _blocks(N, B):
            k = mem.load("K", rj)
            s = mem.alloc(q.shape[0], k.shape[0])
            np.matmul(q, k.T, out=s)
            s *= scale
            mem.store("S", ri, rj, s)
            mem.free(k, s)
        mem.free(q)
    _softmax_rows(mem, N)
    for ri in _blocks(N, B):
        o = mem.alloc(ri.stop - ri.start, d)
        for rj in _blocks(N, B):
            p = mem.load("S", ri, rj)
            v = mem.load("V", rj)
            o += p @ v
            mem.free(p, v)
        mem.store("O", ri, slice(None), o)
        mem.free(o)


def flash_tiles(M, d, N):
    """Tile sizes, following the paper's rule with the roles of Br and Bc swapped,
    because our loop order is swapped (the paper's Algorithm 1 loops over K/V blocks
    outside; we, like the C code and FlashAttention-2, loop over Q blocks outside).
    K/V blocks get at most half of fast memory: Bc = min(d, M / 4d). The Q block
    takes the rest: Br = largest with 2 Br d + 2 Bc d + Br Bc + 3 Br <= M.
    (Q block, O block, K and V blocks, score tile, and m, l, m_new.)"""
    Bc = max(1, min(d, M // (4 * d), N))
    Br = min((M - 2 * Bc * d) // (2 * d + Bc + 3), N)
    if Br < 1:
        raise FastMemoryFull(f"M = {M} is too small for d = {d}")
    return Br, Bc


def flash(mem, N, d, Br=None, Bc=None):
    """src/flash.c: for each block of Br rows of Q, stream every K/V block once,
    keeping only the running max m, running sum l and partial output o.
    Q is read once, O written once, K and V read once per Q block:
    traffic = 2 N d + 2 N d ceil(N / Br), about 4 N^2 d^2 / M = Theta(N^2 d^2 / M)."""
    if Br is None or Bc is None:
        Br, Bc = flash_tiles(mem.M, d, N)
    scale = 1.0 / math.sqrt(d)
    mem.new_slow("O", N, d)
    for ri in _blocks(N, Br):
        br = ri.stop - ri.start
        q = mem.load("Q", ri)
        o = mem.alloc(br, d)
        m = mem.alloc(br, fill=-np.inf)
        l = mem.alloc(br)
        m_new = mem.alloc(br)
        S = mem.alloc(br, Bc)
        for rj in _blocks(N, Bc):
            k = mem.load("K", rj)
            v = mem.load("V", rj)
            s = S[:, :k.shape[0]]
            np.matmul(q, k.T, out=s)
            s *= scale
            np.maximum(m, s.max(axis=1), out=m_new)
            np.subtract(m, m_new, out=m)
            np.exp(m, out=m)                     # m now holds alpha = exp(m_old - m_new)
            o *= m[:, None]                      # rescale old totals
            l *= m
            s -= m_new[:, None]
            np.exp(s, out=s)                     # p = exp(s - m_new)
            l += s.sum(axis=1)
            o += s @ v
            m[:] = m_new
            mem.free(k, v)
        o /= l[:, None]
        mem.store("O", ri, slice(None), o)
        mem.free(q, o, m, l, m_new, S)


ALGORITHMS = {"naive": naive, "blocked": blocked, "flash": flash}


def simulate(variant, Q, K, V, M, **tiles):
    """Run one algorithm. Returns (O, Memory) so callers can read reads/writes/peak."""
    N, d = Q.shape
    mem = Memory(M, Q=Q, K=K, V=V)
    ALGORITHMS[variant](mem, N, d, **tiles)
    return mem.result("O"), mem


def reference(Q, K, V):
    """Plain float64 NumPy attention."""
    Q, K, V = (np.asarray(x, dtype=np.float64) for x in (Q, K, V))
    S = Q @ K.T / math.sqrt(Q.shape[1])
    P = np.exp(S - S.max(axis=1, keepdims=True))
    return (P / P.sum(axis=1, keepdims=True)) @ V


def loglog_slope(xs, ys):
    """Least squares slope of log(y) against log(x)."""
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])
