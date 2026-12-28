"""Runs the PTX that ptxas assembles, without a GPU: enough of PTX 8.8 for the kernels in this directory.

What it checks: arithmetic (rounding included), addressing, natural alignment, reads of memory nobody wrote, barrier and
mbarrier counts, deadlocks. TMA copies and tensor-core operations are queued and finish at random later times, in the
order PTX guarantees and no more, so a missing wait reads poison instead of passing by luck.

What it cannot check: speed, the memory model between proxies or GPUs (every access here is sequentially consistent), and
any place where this file misreads the PTX manual. TMA descriptors are its own encoding, not NVIDIA's.
"""
import random
import re

import numpy as np

U8, U16, U32, U64, I32, I64 = np.uint8, np.uint16, np.uint32, np.uint64, np.int32, np.int64
F16, F32, F64 = np.float16, np.float32, np.float64
TYPES = {"b8": U8, "u8": U8, "s8": np.int8, "b16": U16, "u16": U16, "s16": np.int16, "b32": U32, "u32": U32, "s32": I32, "f32": F32,
         "b64": U64, "u64": U64, "s64": I64, "f64": F64, "f16": F16}
GLOBAL, PARAM, LANES = 1 << 32, 1 << 45, np.arange(32)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


class Fault(Exception):
    pass


def e4m3_dec(c):
    c = np.asarray(c, U8).astype(int)
    e, m = (c >> 3) & 15, c & 7
    v = np.where(e == 0, m * 2.0 ** -9, (8 + m) * 2.0 ** (e - 10.0))
    return np.where((c & 127) == 127, np.nan, np.where(c & 128, -v, v))


def e4m3_enc(x):
    """Nearest, ties to even, saturating at 448."""
    x = np.asarray(x, F64)
    a = np.abs(x)
    e = np.maximum(np.floor(np.log2(np.where(a > 0, a, 1))), -6)
    n = np.rint(a * 2.0 ** (3 - e)).astype(int)
    code = np.minimum(((e.astype(int) + 6) << 3) + n, 0x7e)
    return (np.where(a > 0, code, 0) | np.where(np.signbit(x), 128, 0)).astype(U8)


def bf16_bits(f):
    u = np.asarray(f, F32).view(U32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(U16)


def swz128(a):
    return a ^ ((a >> 3) & 0x70)


# ------------------------------------------------------------------------------------------------------------- parsing
class Entry:
    def __init__(self, name, params, directives, body, module_vars):
        self.name, self.params, self.shared, self.shared_bytes = name, {}, {}, 0
        at = 0
        for p in filter(None, (x.strip() for x in params.split(","))):
            m = re.match(r"\.param\s+(?:\.align\s+(\d+)\s+)?\.(\w+)\s+(?:\.ptr\s+(?:\.(?:align\s+\d+|\w+)\s+)*)?([\w$]+)(?:\[(\d+)\])?", p)
            size = np.dtype(TYPES[m[2]]).itemsize
            align = int(m[1] or size)
            at = (at + align - 1) // align * align
            self.params[m[3]] = (at, size * int(m[4] or 1))
            at += size * int(m[4] or 1)
        self.param_bytes = at
        m = re.search(r"\.reqntid\s+(\d+)", directives)
        self.threads = int(m[1]) if m else None
        m = re.search(r"\.reqnctapercluster\s+(\d+)", directives)
        self.cluster = int(m[1]) if m else 1
        m = re.search(r"\.maxnreg\s+(\d+)", directives)
        self.maxnreg = int(m[1]) if m else 0
        self.labels, self.code = {}, []
        for v in module_vars:  # shared by several entries
            if v.split()[-1].split("[")[0] in body:
                self._one(v, [{}])
        self._statements(body)

    def _statements(self, s):
        scopes, uid, i, n = [{}], 0, 0, len(s)
        while i < n:
            c = s[i]
            if c.isspace() or c == ";":
                i += 1
            elif c == "{":
                uid += 1
                scopes.append({"#": uid})
                i += 1
            elif c == "}":
                scopes.pop()
                i += 1
            else:
                m = re.compile(r"([\w$]+)\s*:(?!:)").match(s, i)
                if m:
                    self.labels[m[1]] = len(self.code)
                    i = m.end()
                    continue
                j = s.index(";", i)
                self._one(" ".join(s[i:j].split()), scopes)
                i = j + 1

    def _one(self, st, scopes):
        if st.startswith("."):
            if m := re.match(r"\.shared\s+(?:\.align\s+(\d+)\s+)?\.(\w+)\s+([\w$]+)(?:\[(\d+)\])?", st):
                size = np.dtype(TYPES[m[2]]).itemsize
                align = int(m[1] or size)
                at = (self.shared_bytes + align - 1) // align * align
                self.shared[m[3]] = at
                self.shared_bytes = at + size * int(m[4] or 1)
            elif len(scopes) > 1 and st.startswith(".reg"):
                for r in re.sub(r"^\.reg\s+\.\w+\s+", "", st).split(","):
                    scopes[-1][r.strip()] = f"{r.strip()}#{scopes[-1]['#']}"
            return
        for sc in scopes[1:]:
            for a, b in sc.items():
                if a != "#":
                    st = re.sub(rf"(?<![\w%#.]){re.escape(a)}(?![\w#])", b, st)
        guard = None
        if m := re.match(r"@(!?)([%\w#]+)\s+", st):
            guard, st = (m[2], bool(m[1])), st[m.end():]
        op, _, rest = st.partition(" ")
        args, depth, cur = [], 0, ""
        for c in rest:
            depth += (c in "[{") - (c in "]}")
            if c == "," and depth == 0:
                args.append(cur.strip())
                cur = ""
            else:
                cur += c
        if cur.strip():
            args.append(cur.strip())
        self.code.append((guard, op, args, st))


def parse(text):
    text = re.sub(r"/\*.*?\*/", " ", re.sub(r"//[^\n]*", "", text), flags=re.S)
    out, depth, top = {}, 0, ""
    for c in text:
        depth += (c == "{") - (c == "}")
        top += c if depth == 0 else ""
    module_vars = [" ".join(v.split()) for v in re.findall(r"\.shared[^;{}]*", top)]
    for m in re.finditer(r"\.entry\s+([\w$]+)\s*\(([^)]*)\)([^{]*)\{", text):
        depth, i = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        out[m[1]] = Entry(m[1], m[2], m[3], text[m.end():i - 1], module_vars)
    return out


# ------------------------------------------------------------------------------------------------------------ machine
class Memory:
    """Device memory of all GPUs. Reading a byte nobody wrote is a fault."""

    def __init__(self, size=1 << 26):
        self.b, self.ok, self.at = np.zeros(size, U8), np.zeros(size, bool), 4096

    def alloc(self, n, fill=None):
        p, self.at = self.at, (self.at + n + 4095) // 4096 * 4096 + 4096  # an unwritten gap after every buffer
        if self.at > len(self.b):
            raise Fault("emulated memory is full")
        if fill is not None:
            self.b[p:p + n], self.ok[p:p + n] = fill, True
        else:
            self.ok[p:p + n] = False
        return GLOBAL + p

    def put(self, a):
        a = np.ascontiguousarray(a)
        return self.alloc(a.nbytes, a.view(U8).reshape(-1) if a.nbytes else None)

    def get(self, p, dtype, shape):
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        i = p - GLOBAL
        if not self.ok[i:i + n].all():
            raise Fault(f"output byte {int(np.argmin(self.ok[i:i + n]))} was never written")
        return self.b[i:i + n].copy().view(dtype).reshape(shape)


class Barrier:
    def __init__(self, count):
        self.count = self.pending = count
        self.tx = self.phase = 0

    def add(self, arrive=0, tx=0):
        if arrive > self.pending:
            raise Fault("mbarrier: more arrivals than its count")
        self.pending -= arrive
        self.tx += tx
        if self.pending == 0 and self.tx == 0:
            self.phase, self.pending = self.phase + 1, self.count


class Cluster:
    def __init__(self, launch, index):
        e = launch.entry
        self.ctas = [Cta(self, launch, index * e.cluster + r, r) for r in range(e.cluster)]
        self.epoch = self.count = 0
        self.tc, self.alloc = [], {}  # tensor-core operations in issue order; ranks waiting in a collective

    def live(self):
        return any(w.live() for c in self.ctas for w in c.warps)


class Cta:
    def __init__(self, cluster, launch, index, rank):
        self.cluster, self.launch, self.index, self.rank = cluster, launch, index, rank
        n = launch.entry.shared_bytes
        self.sm, self.sm_ok = np.full(n, 0xAB, U8), np.zeros(n, bool)
        self.tmem = np.full((128, 512), 0x7fc00000, U32)
        self.mbar, self.bars, self.pool = {}, {}, 0
        self.warps = [Warp(self, w) for w in range(launch.threads // 32 or 1)]


class Launch:
    def __init__(self, entry, grid, args, threads=None):
        self.entry, self.grid = entry, grid
        self.threads = threads or entry.threads
        self.params = np.zeros(entry.param_bytes, U8)
        if len(args) != len(entry.params):
            raise Fault(f"{entry.name} takes {len(entry.params)} parameters, got {len(args)}")
        for (at, size), a in zip(entry.params.values(), args):
            raw = a if isinstance(a, (bytes, bytearray)) else int(a).to_bytes(size, "little")
            if len(raw) != size:
                raise Fault(f"parameter at {at} is {size} bytes, got {len(raw)}")
            self.params[at:at + size] = np.frombuffer(bytes(raw), U8)
        if grid % entry.cluster:
            raise Fault("grid is not a multiple of the cluster size")


class Warp:
    def __init__(self, cta, index):
        self.cta, self.index = cta, index
        self.r = {}
        self.pc = np.zeros(32, int)
        n = min(32, cta.launch.threads - index * 32)
        self.dead = LANES >= n
        self.wait = None       # callable: True once the warp may continue
        self.parked = np.zeros(32, bool)
        self.nreg = cta.launch.entry.maxnreg

    def live(self):
        return not self.dead.all()


class Machine:
    def __init__(self, mem, seed=0, resident=3):
        self.mem, self.rng, self.resident = mem, random.Random(seed), resident
        self.maps, self.tma, self.events, self.cache, self.ns = {}, [], 0, {}, 0

    # TMA descriptors: an id in 128 bytes.
    def tensor_map(self, dtype, base, dims, stride, box, swizzle=128):
        i = len(self.maps) + 1
        self.maps[i] = (dtype, base, dims, stride, box, swizzle)
        if dtype == "b4x16_p64" and (base % 32 or stride % 32 or dims[0] % 128 or box[0] != 128):
            raise Fault("b4x16_p64 needs 32-byte alignment and 128-element rows")
        return i.to_bytes(8, "little") + bytes(120)

    def run(self, *streams):
        """Each stream is a list of launches that run one after another; streams run at the same time."""
        todo = [[s[0], 0, [], list(s[1:])] for s in streams]
        idle = 0
        while True:
            live = []
            for t in todo:
                la, nxt, cl, later = t
                cl[:] = [c for c in cl if c.live()]
                if not cl and nxt * la.entry.cluster == la.grid and later:
                    la, nxt = t[0], _ = later.pop(0), 0
                while len(cl) < self.resident and nxt < la.grid // la.entry.cluster:
                    cl.append(Cluster(la, nxt))
                    nxt += 1
                t[1] = nxt
                live += cl
            if not live:
                break
            before = self.events
            for c in live:
                warps = [w for a in c.ctas for w in a.warps if w.live()]
                self.rng.shuffle(warps)
                for w in warps:
                    if w.wait is None or w.wait():
                        w.wait = None
                        self.slice(w)
                if c.tc and self.rng.random() < .5:
                    self.events += 1
                    for _ in range(self.rng.randint(1, 6)):
                        if c.tc:
                            c.tc.pop(0)()
            if self.tma and self.rng.random() < .5:
                self.events += 1
                self.tma.pop(self.rng.randrange(len(self.tma)))()
            idle = 0 if self.events != before else idle + 1
            if idle > 60:  # nothing but polling
                where = {w.cta.launch.entry.code[int(w.pc[~w.dead].min())][3][:70] for c in live for a in c.ctas for w in a.warps if w.live()}
                raise Fault("deadlock at: " + " | ".join(sorted(where)))
        if self.tma:
            raise Fault("kernel exited with TMA copies in flight")

    def slice(self, w, budget=400):
        """Runs a warp until it blocks, polls in vain, or uses its budget. Lowest program counter first."""
        code = w.cta.launch.entry.code
        for _ in range(budget):
            go = ~w.dead & ~w.parked
            if not go.any():
                if w.dead.all():
                    self.events += 1
                    return
                raise Fault("warp cannot converge at: " + " | ".join({code[p][3][:60] for p in w.pc[w.parked & ~w.dead]}))
            pc = int(w.pc[go].min())
            if pc >= len(code):
                w.dead |= go
                continue
            here = go & (w.pc == pc)
            guard, op, args, text = code[pc]
            m = here
            if guard:
                g = w.r[guard[0]]
                m = here & (~g if guard[1] else g)
            if SYNC.match(op):
                all_here = (w.pc == pc) | w.dead
                if not all_here.all():       # wait for the other lanes to arrive
                    w.parked |= here
                    continue
                here = ~w.dead
                m = here
                w.parked[:] = False
            fn = self.cache.get((id(code), pc)) or self.cache.setdefault((id(code), pc), self.compile(w.cta.launch.entry, op, args))
            w.pc[here] = pc + 1
            try:
                verdict = fn(w, m) if m.any() else None
            except Fault as e:
                raise Fault(f"{e}\n  at: {text}\n  entry {w.cta.launch.entry.name}, CTA {w.cta.index}, warp {w.index}") from None
            self.ns += 1
            self.events += EVENT.match(op) is not None
            if verdict in ("block", "poll"):
                return

    # ------------------------------------------------------------------------------------------------ operands
    def value(self, e, s, dtype):
        """A function warp -> 32 values of dtype."""
        s = s.strip()
        neg = False
        if m := re.fullmatch(r"0[fF]([0-9a-fA-F]{8})", s):
            v = np.full(32, int(m[1], 16), U32).view(F32)
            return lambda w: v.view(dtype) if dtype in (U32, I32, F32) else v
        if re.fullmatch(r"[-0-9a-fA-FxU*/+ ()]+", s) and re.match(r"[-(]*\d", s):
            n = int(eval(s.replace("/", "//").replace("U", "")))
            if dtype in (F32, F64, F16):
                raise Fault(f"integer immediate {s} in a float operand")
            v = np.full(32, n & (2 ** (8 * np.dtype(dtype).itemsize) - 1), U64)
            return lambda w: narrow(v, dtype)
        if re.fullmatch(r"\d+\.\d+", s):
            v = np.full(32, float(s), dtype)
            return lambda w: v
        if s.startswith("%") and (sp := SPECIAL.get(s)):
            return lambda w: narrow(np.broadcast_to(np.asarray(sp(w, self), U64), 32), dtype)
        if s.startswith("!"):
            s, neg = s[1:], True
        if s in e.params:
            v = np.full(32, e.params[s][0], U64)
            return lambda w: narrow(v, dtype)
        if s in e.shared:
            v = np.full(32, e.shared[s], U64)
            return lambda w: narrow(v, dtype)

        def read(w):
            v = w.r.get(s)
            if v is None:  # nvcc selects between a value and an undefined register; give the undefined one a NaN pattern
                v = np.zeros(32, bool) if dtype is bool else np.full(32, 0x7fc0dead7fc0dead, U64)
            if v.dtype == bool:
                return ~v if neg else v
            return narrow(v, dtype)
        return read

    def address(self, e, s):
        """[base + offset] as int64, for register, parameter or variable bases."""
        s = s.strip()[1:-1].strip()
        m = re.match(r"([%$\w#]+)\s*(?:\+\s*(.*))?$", s)
        if not m:
            raise Fault(f"address {s}")
        base, off = self.value(e, m[1], U64), int(eval(m[2])) if m[2] else 0
        return lambda w: base(w).astype(I64) + off

    # ------------------------------------------------------------------------------------------------ memory access
    def space(self, w, kind):
        if kind == "shared":
            return w.cta.sm, w.cta.sm_ok, 0
        if kind == "param":
            return w.cta.launch.params, np.ones(len(w.cta.launch.params), bool), 0
        return self.mem.b, self.mem.ok, GLOBAL

    def load(self, w, kind, addr, size, m):
        buf, ok, base = self.space(w, kind)
        a = addr[m] - base
        self.check(a, size, len(buf), kind)
        ix = a[:, None] + np.arange(size)
        if not ok[ix].all():
            raise Fault(f"{kind} read of memory nobody wrote")
        return buf[ix]

    def store(self, w, kind, addr, data, m):
        buf, ok, base = self.space(w, kind)
        a = addr[m] - base
        self.check(a, data.shape[1], len(buf), kind)
        ix = a[:, None] + np.arange(data.shape[1])
        buf[ix], ok[ix] = data, True

    @staticmethod
    def check(a, size, n, kind):
        if (a < 0).any() or (a + size > n).any():
            raise Fault(f"{kind} access out of bounds")
        if (a % size).any() and kind != "param":
            raise Fault(f"{kind} access of {size} bytes is not {size}-byte aligned")

    def shared_at(self, w, addr):
        """(CTA, offset) of a shared address, which may point into another CTA of the cluster."""
        addr = int(addr)
        return (w.cta if addr < 1 << 24 else w.cta.cluster.ctas[(addr >> 24) - 1]), addr & 0xffffff

    def barrier(self, w, addr):
        c, off = self.shared_at(w, addr)
        if off not in c.mbar:
            raise Fault("mbarrier used before mbarrier.init")
        return c.mbar[off]

    # ------------------------------------------------------------------------------------------------ instructions
    def compile(self, e, op, args):
        p = op.split(".")
        ty = TYPES.get(p[-1], U32)
        val, setr = lambda i, t=ty: self.value(e, args[i], t), lambda i=0: writer(args[i])
        name = p[0]

        if op.startswith("tcgen05") or op.startswith("cp.async") or op.startswith("mbarrier") or op.startswith("barrier") or \
                name in ("bar", "setmaxnreg", "griddepcontrol", "fence", "createpolicy", "mapa", "nanosleep"):
            return self.compile_sync(e, op, args)
        if name == "ret" or name == "exit":
            def f(w, m): w.dead |= m
            return f
        if name == "bra":
            t = e.labels[args[0]]
            def f(w, m): w.pc[m] = t
            return f
        if name in ("ld", "st", "atom"):
            kind = next((k for k in ("global", "shared", "param") if k in p), None)
            n = next((int(x[1:]) for x in p if x in ("v2", "v4", "v8")), 1)
            sz = np.dtype(ty).itemsize
            if any("evict_" in x for x in p) and "L2::cache_hint" not in p and n * sz != 32:
                raise Fault("L2 eviction hints need a 256-bit access")
            if name == "atom":
                a, v, d = self.address(e, args[1]), val(2), setr()
                def f(w, m):
                    out = np.zeros(32, ty)
                    for i in np.flatnonzero(m):
                        one = LANES == i
                        out[i] = self.load(w, kind, a(w), sz, one).view(ty)[0, 0]
                        self.store(w, kind, a(w), np.array([out[i] + v(w)[i]], ty).view(U8)[None], one)
                    d(w, out, m)
                return f
            regs, mem = (args[0], args[1]) if name == "ld" else (args[1], args[0])
            regs = [r.strip() for r in regs.strip("{}").split(",")]
            a = self.address(e, mem)
            if len(regs) != n:
                raise Fault("vector size")
            if name == "ld":
                ds = [writer(r) if r != "_" else None for r in regs]
                def f(w, m):
                    raw = self.load(w, kind, a(w), n * sz, m).copy().view(ty)
                    for i, d in enumerate(ds):
                        if d:
                            out = np.zeros(32, ty)
                            out[m] = raw[:, i]
                            d(w, out, m)
                return f
            vs = [self.value(e, r, ty) for r in regs]
            def f(w, m): self.store(w, kind, a(w), np.stack([v(w)[m] for v in vs], 1).copy().view(U8).reshape(int(m.sum()), -1), m)
            return f
        if name == "cvta":
            v, d = self.value(e, args[1], U64), setr()
            add = PARAM if "param" in p else 0
            def f(w, m): d(w, v(w) + U64(add), m)
            return f
        if name == "mov":
            if p[1] == "pred":
                v, d = self.value(e, args[1], bool), setr()
                def f(w, m): d(w, v(w).astype(bool), m)
                return f
            if args[0].startswith("{"):
                lo, hi = (writer(x.strip()) for x in args[0][1:-1].split(","))
                v = val(1, U32)
                def f(w, m): x = v(w); lo(w, (x & 0xffff).astype(U16), m); hi(w, (x >> 16).astype(U16), m)
                return f
            if args[1].startswith("{"):
                lo, hi = (self.value(e, x, U16) for x in args[1][1:-1].split(","))
                d = setr()
                def f(w, m): d(w, lo(w).astype(U32) | (hi(w).astype(U32) << 16), m)
                return f
            v, d = val(1), setr()
            def f(w, m): d(w, v(w), m)
            return f
        if name == "shfl":
            v, lane = val(1, U32), val(2, U32)
            reg, _, pred = args[0].partition("|")
            d, valid = writer(reg), writer(pred or "_")
            if p[2] != "bfly":
                raise Fault("only shfl.sync.bfly")
            def f(w, m):
                src = LANES ^ lane(w).astype(int)
                d(w, v(w)[src], m)
                valid(w, m[src], m)
            return f
        if name == "setp":
            t = {"b32": U32, "b64": U64}.get(p[2], ty)
            a, b, d = val(1, t), val(2, t), setr()
            c = {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal}[p[1]]
            def f(w, m): d(w, c(a(w), b(w)), m)
            return f
        if name == "selp":
            a, b, c, d = val(1), val(2), self.value(e, args[3], bool), setr()
            def f(w, m): d(w, np.where(c(w), a(w), b(w)), m)
            return f
        if name == "cvt":
            return self.compile_cvt(e, p, args)
        if name == "prmt":
            a, b, c, d = val(1, U32), val(2, U32), val(3, U32), setr()
            def f(w, m):
                by = np.concatenate([a(w)[:, None].copy().view(U8).reshape(32, 4), b(w)[:, None].copy().view(U8).reshape(32, 4)], 1)
                s = c(w)
                out = np.zeros(32, U32)
                for i in range(4):
                    k = (s >> U32(4 * i)) & U32(15)
                    if (k & 8).any():
                        raise Fault("prmt sign mode")
                    out |= by[LANES, k.astype(int)].astype(U32) << U32(8 * i)
                d(w, out, m)
            return f
        if p[-1] == "f16x2":
            n = {"fma": 3, "mul": 2, "add": 2}[name]
            vs, d = [val(1 + i, U32) for i in range(n)], setr()
            def f(w, m):
                x = [v(w)[:, None].copy().view(F16).astype(F64) for v in vs]
                with np.errstate(over="ignore", invalid="ignore"):
                    y = x[0] * x[1] + x[2] if name == "fma" else x[0] * x[1] if name == "mul" else x[0] + x[1]
                    d(w, y.astype(F16).view(U32)[:, 0], m)
            return f
        if ty in (F32, F64):
            return self.compile_float(name, p, [val(i) for i in range(1, len(args))], setr())
        if p[-1] == "pred":
            a, b, d = self.value(e, args[1], bool), self.value(e, args[2], bool) if len(args) > 2 else None, setr()
            g = {"and": np.logical_and, "or": np.logical_or, "xor": np.logical_xor}.get(name)
            def f(w, m): d(w, g(a(w), b(w)) if g else ~a(w), m)
            return f
        # integers, computed on unsigned words or on Python-exact 64-bit values
        wide = p[1] == "wide"
        vs, d = [val(i) for i in range(1, len(args))], setr()
        if name in ("shl", "shr"):
            n, bits = val(2, U32), 8 * np.dtype(ty).itemsize
            def f(w, m):
                x, s = vs[0](w), np.minimum(n(w), bits - 1).astype(ty)
                r = x << s if name == "shl" else x >> s
                d(w, np.where(n(w) >= bits, 0 if name == "shl" or ty not in (I32, I64) else x >> ty(bits - 1), r).astype(ty), m)
            return f
        if name == "mul" and p[1] == "hi" and ty in (U32, I32):
            def f(w, m): d(w, ((vs[0](w).astype(I64) * vs[1](w).astype(I64)) >> 32).astype(ty) if ty is I32 else
                           ((vs[0](w).astype(U64) * vs[1](w).astype(U64)) >> U64(32)).astype(U32), m)
            return f
        fn = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "and": lambda a, b: a & b, "or": lambda a, b: a | b,
              "xor": lambda a, b: a ^ b, "not": lambda a: ~a, "neg": lambda a: -a, "min": np.minimum, "max": np.maximum,
              "div": lambda a, b: trunc_div(a, b), "rem": lambda a, b: a - b * trunc_div(a, b),
              "mul": lambda a, b: a * b, "mad": lambda a, b, c: a * b + c}.get(name)
        if fn is None or (name in ("mul", "mad") and p[1] not in ("lo", "wide")):
            raise Fault(f"unsupported instruction {op}")
        def f(w, m):
            x = [v(w) for v in vs]
            if wide:
                big = I64 if ty is I32 else U64
                x = [v.astype(big) for v in x]
            with np.errstate(over="ignore"):
                d(w, fn(*x), m)
        return f

    def compile_float(self, name, p, vs, d):
        def approx(x):  # within one unit in the last place, like the hardware
            return x * (1 + (self.rng.random() - .5) * 2.0 ** -23)
        fn = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "fma": lambda a, b, c: a * b + c,
              "mad": lambda a, b, c: a * b + c, "abs": np.abs, "neg": np.negative, "min": np.fmin, "max": np.fmax,
              "rsqrt": lambda a: approx(1 / np.sqrt(a)), "rcp": lambda a: approx(1 / a), "ex2": lambda a: approx(np.exp2(a))}.get(name)
        if fn is None:
            raise Fault(f"unsupported float instruction {name}")
        def f(w, m):
            with np.errstate(all="ignore"):
                y = fn(*[v(w).astype(F64) for v in vs])
                r = y.astype(F32)
                if "rm" in p:
                    r = np.where(r > y, np.nextafter(r, F32(-np.inf)), r).astype(F32)
            d(w, r, m)
        return f

    def compile_cvt(self, e, p, args):
        dst, src = p[-2], p[-1]
        d = writer(args[0])
        if dst == "e4m3x2":
            hi, lo = self.value(e, args[1], F32), self.value(e, args[2], F32)
            def f(w, m): d(w, e4m3_enc(lo(w)).astype(U16) | (e4m3_enc(hi(w)).astype(U16) << 8), m)
            return f
        if dst == "bf16x2":
            hi, lo = self.value(e, args[1], F32), self.value(e, args[2], F32)
            def f(w, m): d(w, bf16_bits(lo(w)).astype(U32) | (bf16_bits(hi(w)).astype(U32) << 16), m)
            return f
        v = self.value(e, args[1], TYPES[src])
        if dst == "bf16":
            def f(w, m): d(w, bf16_bits(v(w)), m)
        elif "sat" in p and dst == "f32":
            def f(w, m): d(w, np.clip(np.nan_to_num(v(w), nan=0.0), 0, 1).astype(F32), m)
        else:
            t = TYPES[dst]
            if src[0] == "f" and dst[0] != "f":
                raise Fault("float to integer conversion")
            def f(w, m): d(w, v(w).astype(t), m)
        return f

    # ------------------------------------------------------------------------------------- barriers, TMA, tensor cores
    def compile_sync(self, e, op, args):
        val, adr = lambda i, t=U32: self.value(e, args[i], t), lambda i: self.address(e, args[i])
        first = lambda m: int(np.flatnonzero(m)[0])
        nop = lambda w, m: None

        if op.startswith(("griddepcontrol", "fence", "tcgen05.fence", "tcgen05.wait", "tcgen05.relinquish", "nanosleep", "bar.warp")):
            return (lambda w, m: "poll") if op.startswith("nanosleep") else nop
        if op.startswith("createpolicy"):
            d = writer(args[0])
            return lambda w, m: d(w, np.ones(32, U64), m)
        if op.startswith("mapa"):
            a, r, d = val(1), val(2), writer(args[0])
            return lambda w, m: d(w, ((r(w) + U32(1)) << U32(24)) | (a(w) & U32(0xffffff)), m)
        if op.startswith("setmaxnreg"):
            n = int(args[0])
            def f(w, m):
                grow = n - w.nreg
                if (grow > 0) != (".inc" in op) and grow:
                    raise Fault("setmaxnreg goes the wrong way")
                if grow > w.cta.pool:
                    w.pc[m] -= 1
                    w.wait = lambda: w.cta.pool >= grow
                    return "block"
                w.cta.pool -= grow
                w.nreg = n
            return f
        if op.startswith(("bar.sync", "barrier.cta.sync")):
            i = args[0]
            n = int(args[1]) if len(args) > 1 else None
            def f(w, m):
                b = w.cta.bars.setdefault(i, [0, 0])
                mine = b[1]
                b[0] += int(m.sum())
                need = n or w.cta.launch.threads
                if b[0] > need:
                    raise Fault("barrier: too many threads")
                if b[0] == need:
                    b[0], b[1] = 0, b[1] + 1
                    return
                w.wait = lambda: b[1] > mine
                return "block"
            return f
        if op.startswith("barrier.cluster.arrive"):
            def f(w, m):
                c = w.cta.cluster
                w.epoch = c.epoch
                c.count += int(m.sum())
                if c.count == w.cta.launch.threads * len(c.ctas):
                    c.count, c.epoch = 0, c.epoch + 1
            return f
        if op.startswith("barrier.cluster.wait"):
            def f(w, m):
                if w.cta.cluster.epoch <= w.epoch:
                    w.wait = lambda: w.cta.cluster.epoch > w.epoch
                    return "block"
            return f

        if op.startswith("mbarrier.init"):
            a, n = adr(0), val(1)
            def f(w, m):
                for i in np.flatnonzero(m):
                    c, off = self.shared_at(w, a(w)[i])
                    c.mbar[off] = Barrier(int(n(w)[i]))
            return f
        if op.startswith("mbarrier.try_wait.parity"):
            d, a, par = writer(args[0]), adr(1), val(2)
            def f(w, m):
                out = np.zeros(32, bool)
                for i in np.flatnonzero(m):
                    c, _ = self.shared_at(w, a(w)[i])
                    if c is not w.cta:
                        raise Fault("waiting on a remote mbarrier")
                    out[i] = (self.barrier(w, a(w)[i]).phase & 1) != par(w)[i]
                d(w, out, m)
                return None if out[m].all() else "poll"
            return f
        if op.startswith("mbarrier.arrive"):
            a, n = adr(1), val(2) if "expect_tx" in op else None
            def f(w, m):
                for i in np.flatnonzero(m):
                    b = self.barrier(w, a(w)[i])
                    if n:
                        b.tx += int(n(w)[i])
                    b.add(arrive=1)
            return f

        if op.startswith("cp.async.bulk.shared"):  # linear: global to shared memory
            dst, src, n, bar = adr(0), self.address(e, args[1]), val(2), adr(3)
            def f(w, m):
                for i in np.flatnonzero(m):
                    (c, at), g, size = self.shared_at(w, dst(w)[i]), int(src(w)[i]) - GLOBAL, int(n(w)[i])
                    if at % 16 or g % 16 or size % 16:
                        raise Fault("bulk copy alignment")
                    def go(c=c, at=at, g=g, size=size, b=self.barrier(w, bar(w)[i])):
                        if not self.mem.ok[g:g + size].all():
                            raise Fault("bulk copy of memory nobody wrote")
                        c.sm[at:at + size], c.sm_ok[at:at + size] = self.mem.b[g:g + size], True
                        b.add(tx=-size)
                    self.tma.append(go)
            return f
        if op.startswith("cp.async.bulk.tensor.2d"):
            vec = args[1].strip("[]")
            mp, crd = vec.split(",", 1)
            crd = [self.value(e, c, I32) for c in crd.strip(" {}").split(",")]
            dst, mp, bar = adr(0), self.value(e, mp, U64), adr(2)
            def f(w, m):
                for i in np.flatnonzero(m):
                    off = int(mp(w)[i]) - PARAM
                    t = self.maps[int.from_bytes(bytes(w.cta.launch.params[off:off + 8]), "little")]
                    c, at = self.shared_at(w, dst(w)[i])
                    b, xy = self.barrier(w, bar(w)[i]), [int(v(w)[i]) for v in crd]
                    if at % 128 or (t[0] == "b4x16_p64" and xy[0] % 128):
                        raise Fault("TMA alignment")
                    self.tma.append(lambda t=t, c=c, at=at, b=b, xy=xy: self.tma_copy(t, c, at, b, xy))
            return f

        if op.startswith("tcgen05.alloc"):
            a, n = adr(0), val(1)
            def f(w, m):
                cl = w.cta.cluster
                cl.alloc[w.cta.rank] = True
                base = 512 - int(n(w)[0])
                self.store(w, "shared", a(w), np.array([base], U32).view(U8)[None], LANES == first(m))
                if len(cl.alloc) < len(cl.ctas):
                    w.wait = lambda: len(cl.alloc) == len(cl.ctas)
                    return "block"
            return f
        if op.startswith("tcgen05.dealloc"):
            def f(w, m):
                if w.cta.cluster.tc:
                    raise Fault("tensor memory freed with operations in flight")
            return f
        if op.startswith("tcgen05.ld.sync.aligned.32x32b"):
            ds = [writer(r.strip()) for r in args[0].strip("{}").split(",")]
            a = adr(1)
            def f(w, m):
                at = int(a(w)[first(m)])
                lane, col = at >> 16, at & 0xffff
                if lane != w.index % 4 * 32:
                    raise Fault("tcgen05.ld outside this warp's lanes")
                for i, d in enumerate(ds):
                    d(w, w.cta.tmem[lane:lane + 32, col + i], m)
            return f
        if re.match(r"tcgen05\.(cp|mma|commit)\.cta_group::", op) and int(op.split("cta_group::")[1][0]) != len(range(e.cluster)):
            raise Fault("cta_group does not match the cluster")
        if re.match(r"tcgen05\.cp\.cta_group::[12]\.32x128b\.warpx4", op):
            a, s = adr(0), val(1, U64)
            def f(w, m):
                for i in np.flatnonzero(m):
                    col, d, cl = int(a(w)[i]), int(s(w)[i]), w.cta.cluster
                    def go(col=col, d=d):
                        src, sbo = (d & 0x3fff) << 4, ((d >> 32) & 0x3fff) << 4
                        if sbo != 128 or d >> 61:
                            raise Fault("tcgen05.cp descriptor")
                        for c in cl.ctas:
                            # Words nobody wrote stay poison: a 32-token scale atom only fills one word in four.
                            c.tmem[:, col:col + 4] = np.tile(c.sm[src:src + 512].view(U32).reshape(32, 4), (4, 1))
                    cl.tc.append(go)
            return f
        if re.match(r"tcgen05\.mma\.cta_group::[12]\.kind::mxf8f6f4\.block_scale\.scale_vec::1X", op):
            d, a, b, i_, sa, sb = adr(0), val(1, U64), val(2, U64), val(3), adr(4), adr(5)
            acc = self.value(e, args[6], bool)
            def f(w, m):
                for i in np.flatnonzero(m):
                    x = [int(v(w)[i]) for v in (d, a, b, i_, sa, sb)] + [bool(acc(w)[i])]
                    cl = w.cta.cluster
                    cl.tc.append(lambda x=x: self.mma(cl, *x))
            return f
        if op.startswith("tcgen05.commit"):
            a, mask = adr(0), val(1, U16) if "multicast" in op else None
            def f(w, m):
                for i in np.flatnonzero(m):
                    at, cl = int(a(w)[i]), w.cta.cluster
                    bars = [c.mbar[at] for c in cl.ctas if int(mask(w)[i]) >> c.rank & 1] if mask else [self.barrier(w, at)]
                    cl.tc.append(lambda bars=bars: [b.add(arrive=1) for b in bars])
            return f
        raise Fault(f"unsupported instruction {op}")

    def tma_copy(self, t, c, at, bar, xy):
        dtype, base, dims, stride, box, swizzle = t
        bits = 4 if dtype == "b4x16_p64" else 8
        nb = box[0] * bits // 8
        for r in range(box[1]):
            row = np.zeros(nb, U8)
            y, x = xy[1] + r, xy[0] * bits // 8
            n = min(nb, dims[0] * bits // 8 - x)
            if 0 <= y < dims[1] and n > 0:
                g = base - GLOBAL + y * stride + x
                if not self.mem.ok[g:g + n].all():
                    raise Fault("TMA read of memory nobody wrote")
                row[:n] = self.mem.b[g:g + n]
            if bits == 4:  # 8 packed bytes, then 8 that stay garbage
                row = np.concatenate([row.reshape(-1, 8), np.full((nb // 8, 8), 0xEE, U8)], 1).reshape(-1)
            a = at + r * 128 + np.arange(128)
            a = swz128(a) if swizzle == 128 else a
            c.sm[a], c.sm_ok[a] = row, True
        bar.add(tx=-nb * box[1])

    def mma(self, cl, d, a, b, idesc, sfa, sfb, acc):
        """Fields as in the instruction descriptor table for kind::mxf8f6f4, 32 elements along K; 128 rows of A per CTA."""
        M, N, qb, qa = ((idesc >> 27) & 3) * 128, ((idesc >> 17) & 63) * 8, (idesc >> 4) & 3, (idesc >> 29) & 3
        at, bt = (idesc >> 7) & 7, (idesc >> 10) & 7
        if (at, bt) != (0, 5) or M != 128 * len(cl.ctas) or N % 16 or not idesc >> 23 & 1 or idesc & RESERVED:
            raise Fault(f"instruction descriptor {idesc:#x}")

        def rows(c, desc, n):
            """Bytes, and which of them somebody wrote."""
            start, sbo = (desc & 0x3fff) << 4, ((desc >> 32) & 0x3fff) << 4
            if (desc >> 61) != 2 or (desc >> 46) & 7 != 1:
                raise Fault("shared memory descriptor")
            r = np.arange(n)[:, None]
            ix = swz128(start + r // 8 * sbo + r % 8 * 128 + np.arange(32))
            return c.sm[ix], c.sm_ok[ix]

        def scale(c, col, n, q):
            r = np.arange(n)
            code = (c.tmem[r % 32, col + r % 128 // 32 + r // 128 * 4] >> U32(8 * q)) & U32(255)
            return 2.0 ** (code.astype(F64) - 127)

        n = N // len(cl.ctas)
        raw, ok = (np.concatenate(x) for x in zip(*[rows(c, b, n) for c in cl.ctas]))
        if not ok.all():
            raise Fault("tensor core read weights nobody wrote")
        raw = raw.reshape(N, 2, 16)[:, :, :8].reshape(N, 16)  # the packed half of each 16 bytes
        B = np.stack([E2M1[raw & 15], E2M1[raw >> 4]], 2).reshape(N, 32)
        for c in cl.ctas:
            raw, ok = rows(c, a, 128)  # token rows nobody loaded give NaN in their lanes, which nobody may use
            A = np.where(ok, e4m3_dec(raw), np.nan) * scale(c, sfa, 128, qa)[:, None]
            y = A @ (B * scale(c, sfb, N, qb)[:, None]).T
            old = c.tmem[:, d:d + N].view(F32).astype(F64) if acc else 0.0
            c.tmem[:, d:d + N] = (y + old).astype(F32).view(U32)


# Bits of the mxf8f6f4 descriptor that must be zero here: reserved, sparsity, negate, transpose, 128-lane scales, K = 64.
RESERVED = 0xF | 1 << 6 | 0xF << 13 | 3 << 24 | 1 << 26 | 1 << 31
EVENT = re.compile(r"st\.|atom|bar|mbarrier\.(init|arrive)|tcgen05|cp\.|setmaxnreg|shfl")  # steps that count as progress
SYNC = re.compile(r"shfl\.sync|bar\.|barrier\.|tcgen05\.(ld|alloc|dealloc|wait|relinquish)|setmaxnreg")
SPECIAL = {
    "%tid.x": lambda w, _: w.index * 32 + LANES, "%tid.y": lambda w, _: 0, "%tid.z": lambda w, _: 0,
    "%ntid.x": lambda w, _: w.cta.launch.threads, "%laneid": lambda w, _: LANES,
    "%ctaid.x": lambda w, _: w.cta.index, "%nctaid.x": lambda w, _: w.cta.launch.grid,
    "%cluster_ctarank": lambda w, _: w.cta.rank, "%globaltimer": lambda w, mc: mc.ns,
}


def narrow(v, dtype):
    """Reinterprets the low bits of a register."""
    if v.dtype == dtype:
        return v
    n, have = np.dtype(dtype).itemsize, v.dtype.itemsize
    raw = v.view(np.dtype(f"u{have}"))
    return raw.astype(np.dtype(f"u{n}")).view(dtype)


def trunc_div(a, b):
    if (b == 0).any():
        raise Fault("integer division by zero")
    q = np.abs(a.astype(I64)) // np.abs(b.astype(I64)) if a.dtype in (I32, I64) else a // b
    return (q * np.sign(a.astype(I64)) * np.sign(b.astype(I64))).astype(a.dtype) if a.dtype in (I32, I64) else q


def writer(name):
    name = name.strip()

    def put(w, v, m):
        if name == "_":
            return
        old = w.r.get(name)
        if m.all():
            w.r[name] = np.array(v)
        elif old is None or old.dtype != v.dtype:
            # Lanes that never wrote the register keep zero bits; a different type is a reinterpretation.
            keep = np.zeros(32, v.dtype) if old is None else (old if v.dtype == bool else narrow(old, v.dtype))
            w.r[name] = np.where(m, v, keep).astype(v.dtype)
        else:
            w.r[name] = np.where(m, v, old)
    return put
