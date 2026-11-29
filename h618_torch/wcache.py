"""Packed-weight cache: keep a GEMM's rearranged B (and its f16 copy) between calls.

A GEMM has to rearrange B into the micro-kernel's panel layout before it can use it. For a
weight that does not change - inference, or a frozen layer - that work is pure overhead, and
it is not small: packing a 4096x4096 float32 weight costs about 2.5 single-row GEMMs on the
same weight, so a decoder that re-packed per step would spend most of its time packing.

Two levels, both transparent to the caller:

* in-process - `ensure()` keeps the packed panels in the library, keyed by a name; a hit is a
  shape/precision/`tensor._version` check and costs about a microsecond.
* on disk - with a directory set (`H618_WCACHE_DIR`, `set_dir()`, or `prepack()`), the panels
  are also written to a file, so the *next process* imports them instead of packing. That is
  the one that matters for short-lived programs: a one-shot CLI, a restarted notebook kernel,
  a `python infer.py` per query. The blob is memory-mapped and the library *adopts* the panels
  where they are (`h618_wcache_adopt`): no copy and no 64 MB allocation, the pages come out of
  the page cache as the kernels read them - 7x to 50x cheaper than packing (see
  bench/bench_wcache.py), and the file stays the only copy.

    ops.linear(x, w, cache_w="fc")           # first call packs, the rest reuse
    wcache.set_dir("~/.cache/h618")          # ...and the next process imports instead
    h618_torch.prepack(model, sample)        # do it ahead of time, from the model itself

A blob is reused only when the shape, the storage precision, the transpose flag, the tile
configuration (`kc`, `nr`), the panel format and the weight's own content all match: the
content check is a 512 KB sample by default (`strict=True` hashes everything, at about the
cost of packing) and `set_dir(stamp=...)` pins the whole directory to one model, which makes
reuse exact. The cache lives in the library; sizes are in its accounting, see info().

On disk: <dir>/<digest>.wpack = a 60-byte header + the packed panels, written through a temp
file and renamed, so a reader never sees half a blob. The panels are float32 on most builds
and fp16 for an f16 weight on a build with FP16 FML (`h618_panel_prec`), which makes that blob
half as long; the header records which, so a blob is never read as the wrong format.
"""
import glob
import hashlib
import mmap
import os
import struct
import threading
import time
import warnings
import weakref

import torch

from . import _lib

CAP_MB = _lib.default_cache_mb()                  # budget for the sum of all packed weights
DISK_MB = int(os.environ.get("H618_WCACHE_DISK_MB", "2048"))
SAMPLE_KB = int(os.environ.get("H618_WCACHE_SAMPLE_KB", "512"))
STRICT = os.environ.get("H618_WCACHE_VERIFY", "").lower() in ("1", "full", "strict")

# version 2: the header records the panel format (fp16 panels on FP16 FML builds), so the
# layout changed; version 1 blobs (float32 panels only) are simply not read and get rewritten
_MAGIC = b"H618WP\x00\x02"
# magic, N, K, prec, tb, kc, nr, panel prec, floats, sample digest
_HDR = struct.Struct("<8s7iq16s")
_entries = {}
_refused = {}                         # name -> (sig, version): weights that did not fit
_maps = {}                            # key -> (mapping, blob path): adopted panels
_lock = threading.Lock()
_dir = os.environ.get("H618_WCACHE_DIR") or None
_stamp = os.environ.get("H618_WCACHE_STAMP") or ""
_counts = {"pack": 0, "import": 0, "write": 0, "miss": 0, "refused": 0}


def _key(name):
    """Stable 64-bit key for a name (0 is reserved for 'no cache' in the C API)."""
    h = int.from_bytes(hashlib.blake2b(str(name).encode(), digest_size=8).digest(), "little")
    return (h & ((1 << 63) - 1)) or 1


def _layout():
    """(kc, nr) of the library's tile configuration - part of a blob's identity."""
    if not _lib.available():
        return (0, 0)
    try:
        return _lib.default_ctx().wcache_layout()
    except Exception:                       # noqa: BLE001 - library predates the call
        return (0, 0)


def _stored_dtype(t, precision):
    """The dtype B is kept in: its own, unless it is f32 and f16/bf16 was asked for."""
    from . import ops
    want = ops._TORCH_DT.get(precision or ops.get_precision())
    if want is not None and want is not torch.float32 and t.dtype is torch.float32:
        return want
    return t.dtype


def _sample_digest(b, strict=False):
    """16-byte digest over a sample of B (plus shape and dtype), for blob identity.

    Reading all of a 4 GB model's weights to hash them would cost about as much as packing
    them, so the default sample is 64 evenly spaced blocks of 8 KB: enough that different
    weights essentially never collide, cheap enough (~0.2 ms) to run on every lookup. `strict`
    hashes all of B instead - use it if weights change in a few elements between runs.
    """
    raw = b.detach().reshape(-1).view(torch.uint8).numpy()      # zero-copy byte view
    h = hashlib.blake2b(digest_size=16)
    h.update(("%s|%s|%s" % (_stamp, tuple(b.shape), b.dtype)).encode())
    n = raw.size
    per = max(1, (SAMPLE_KB * 1024) // 64)
    if strict or n <= per * 64:
        h.update(raw.tobytes())
    else:
        step = (n - per) / 63.0
        for i in range(64):
            s = int(i * step)
            h.update(raw[s:s + per].tobytes())
    return h.digest()


def _blob_path(d, digest):
    return os.path.join(d, digest.hex() + ".wpack")


def _write_blob(d, digest, N, K, prec, tb, lay, pp, blob):
    """Atomically write one packed weight (header + panels) into the cache directory."""
    path = _blob_path(d, digest)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    hdr = _HDR.pack(_MAGIC, int(N), int(K), int(prec), int(bool(tb)), int(lay[0]), int(lay[1]),
                    int(pp), int(blob.numel()), digest)
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(blob.detach().contiguous().numpy().tobytes())
    os.replace(tmp, path)
    return path


def _read_blob(d, digest, N, K, prec, tb, lay, pp):
    """(panels, keepalive) from disk, or None when absent/for another shape/tiles/content.

    The panels are *mapped*, not read: the caller adopts them in place, so a weight costs one
    pass over the page cache (the kernels' first read) instead of three (read into bytes, copy
    into a bytearray, copy into the panels). `keepalive` is the mapping that has to outlive the
    entry - and it is the same object as `panels` when no mapping was possible, which tells the
    caller to copy instead of adopt.
    """
    path = _blob_path(d, digest)
    try:
        with open(path, "rb") as f:
            head = f.read(_HDR.size)
            if len(head) != _HDR.size:
                return None
            magic, n, k, p, t, kc, nr, fpp, nf, dg = _HDR.unpack(head)
            if (magic != _MAGIC or dg != digest
                    or (n, k, p, t, kc, nr, fpp) != (int(N), int(K), int(prec), int(bool(tb)),
                                                     int(lay[0]), int(lay[1]), int(pp))):
                return None
            try:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
                data = f.read(int(nf) * 4)              # no mmap (odd filesystem): copy
                if len(data) != nf * 4:
                    return None
                buf = torch.empty(int(nf), dtype=torch.float32)
                buf.copy_(torch.frombuffer(bytearray(data), dtype=torch.float32))
                return buf, buf
    except (OSError, struct.error):
        return None
    if mm.size() != _HDR.size + int(nf) * 4:
        mm.close()
        return None
    for advice in ("MADV_SEQUENTIAL", "MADV_WILLNEED"):
        hint = getattr(mmap, advice, None)          # Linux: read ahead in large chunks
        if hint is not None:
            try:
                mm.madvise(hint)
            except (OSError, ValueError):
                pass
    with warnings.catch_warnings():                     # read-only mapping: we never write it
        warnings.simplefilter("ignore", UserWarning)
        panels = torch.frombuffer(mm, dtype=torch.float32, count=int(nf),
                                  offset=_HDR.size)
    return panels, mm


def _release_map(key):
    """Close the mapping for `key`, if any (the library must not point into it any more)."""
    with _lock:
        got = _maps.pop(key, None)
    if got is not None:
        try:
            got[0].close()
        except (BufferError, OSError):
            pass


def _release_all_maps():
    with _lock:
        items = list(_maps.items())
        _maps.clear()
    for _, (mm, _path) in items:
        try:
            mm.close()
        except (BufferError, OSError):
            pass


def _sync_map(key):
    """Drop a mapping whose entry the library no longer points at (evicted or replaced)."""
    with _lock:
        got = _maps.get(key)
    if got is None:
        return
    if _lib.default_ctx().wcache_owner(key) != id(got[0]):
        _release_map(key)


def _count(kind):
    with _lock:
        _counts[kind] = _counts.get(kind, 0) + 1


def _remember(name, key, sig, ver, tensor, meta):
    with _lock:
        _entries[name] = {"key": key, "sig": sig, "ver": ver, "ref": weakref.ref(tensor),
                          "meta": meta}
        if len(_entries) > 2048:                    # forget names whose tensor is long gone
            for stale in [k for k, e in _entries.items() if e["ref"]() is None]:
                _entries.pop(stale, None)


def _trim_maps():
    """Close mappings whose entry the library evicted (the cap is in bytes, not in maps)."""
    with _lock:
        items = list(_maps.items())
    if not items:
        return
    ctx = _lib.default_ctx()
    for key, (mm, _path) in items:
        if ctx.wcache_owner(key) != id(mm):
            _release_map(key)


def _mapped_paths():
    with _lock:
        return {path for _mm, path in _maps.values()}


def _trim_disk():
    """Keep the cache directory roughly under DISK_MB, deleting the least recently used."""
    if not _dir or DISK_MB <= 0:
        return
    try:
        files = [(os.path.getmtime(p), p, os.path.getsize(p))
                 for p in glob.glob(os.path.join(_dir, "*.wpack"))]
    except OSError:
        return
    busy = _mapped_paths()                          # mapped blobs cannot be deleted (Windows)
    total = sum(sz for _, _, sz in files)
    limit = DISK_MB * (1 << 20)
    for _, path, sz in sorted(files):
        if total <= limit:
            break
        if path in busy:
            continue
        try:
            os.remove(path)
            total -= sz
        except OSError:
            continue


def ensure(name, tensor, precision=None, transpose_b=False):
    """Pack `tensor` under `name` if the cached copy is stale; returns the cache key, or None
    when the weight does not fit the cache budget (the caller then runs uncached).

    A change is noticed through the tensor's version counter, a different tensor object, or an
    optimizer step. Writes through `.data` (and other writes that bypass autograd) show none
    of these: call clear() or drop(name) after them.

    Inference tensors (created under torch.inference_mode) have no version counter, so a
    change to one could not be noticed: they are never cached and None is returned.

    A hit costs a shape/version comparison. A miss packs - or, with a cache directory set,
    imports the panels another process wrote, which skips the conversion and the scatter.
    """
    from . import ops
    if tensor.is_inference():
        return None
    prec = precision or ops.get_precision()
    stored = _stored_dtype(tensor, prec)
    lay = _layout()
    sig = (tuple(tensor.shape), tensor.dtype, stored, bool(transpose_b), lay)
    ver = tensor._version
    with _lock:
        ent = _entries.get(name)
        hit = (ent is not None and ent["sig"] == sig and ent["ref"]() is tensor
               and ent["ver"] == ver)
        key = ent["key"] if ent is not None else _key(name)
        if not hit and _refused.get(name) == (sig, ver):
            return None                       # did not fit last time and nothing changed
    # the library can drop an entry on its own (full table, set_tiles): ask before trusting
    if hit and _lib.default_ctx().wcache_owner(key) >= 0:
        return key
    # from here on it is slow (convert, sample, pack): keep it outside the lock
    b = tensor if tensor.is_contiguous() else tensor.contiguous()
    if stored is not tensor.dtype:
        b = b.to(stored)
    N, K = (b.shape[0], b.shape[1]) if transpose_b else (b.shape[1], b.shape[0])
    code = _lib.PRECISIONS[ops._DT_PREC.get(b.dtype, "f32")]
    ctx = _lib.default_ctx()
    # Nothing here proves that panels already stored under this key are current, and the
    # library's pack/import calls keep them whenever the shape matches. Forget them first,
    # or a changed weight would go on being multiplied with its old values.
    ctx.wcache_drop(key)
    _release_map(key)
    pp = ctx.panel_prec(code)                    # f16 panels only on an FP16 FML build
    meta = {"nk": (N, K), "code": code, "tb": bool(transpose_b), "stored": stored, "pp": pp,
            "prec": prec}
    digest = _sample_digest(b, STRICT) if _dir else None
    if _dir:
        got = _read_blob(_dir, digest, N, K, code, transpose_b, lay, pp)
        if got is not None:
            blob, keep = got
            try:
                if keep is blob:                 # no mapping available: copy the panels in
                    ctx.wcache_import(key, N, K, code, transpose_b, blob)
                else:                            # map them in place: x2 faster than packing
                    ctx.wcache_adopt(key, N, K, code, transpose_b, blob, id(keep))
            except RuntimeError:
                if keep is not blob:
                    keep.close()
            else:
                if keep is not blob:
                    _sync_map(key)               # an older mapping for this key is dead now
                    with _lock:
                        _maps[key] = (keep, _blob_path(_dir, digest))
                    _trim_maps()
                _remember(name, key, sig, ver, tensor, meta)
                _count("import")
                return key
        _count("miss")
    try:
        ctx.wcache_pack(key, N, K, b.data_ptr(), b.stride(0), code, transpose_b)
    except _lib.H618NoMemory:
        try:
            if not _drop_dead():                  # weights of deleted models make room
                raise
            ctx.wcache_pack(key, N, K, b.data_ptr(), b.stride(0), code, transpose_b)
        except _lib.H618NoMemory:
            with _lock:
                _entries.pop(name, None)
                _refused[name] = (sig, ver)
            _sync_map(key)
            _count("refused")
            return None
    _sync_map(key)                               # the entry is the library's own now
    _remember(name, key, sig, ver, tensor, meta)
    _count("pack")
    if _dir:
        blob = ctx.wcache_export(key, N, K)
        if blob is not None:
            try:
                _write_blob(_dir, digest, N, K, code, transpose_b, lay, pp, blob)
                _count("write")
                _trim_disk()
            except OSError:
                pass                            # a read-only or full cache dir must not fail
    return key


def _drop_dead():
    """Forget cached weights whose tensor no longer exists; returns how many."""
    with _lock:
        dead = [n for n, e in _entries.items() if e["ref"]() is None]
    for n in dead:
        drop(n)
    return len(dead)


def set_dir(path=None, stamp=None, strict=None):
    """Point the on-disk cache at `path` (created if needed); None turns the disk cache off.

    stamp: a string that identifies the *model* (a checkpoint name, a config hash, ...). Blobs
    written under another stamp are never used, which makes reuse exact even if the sampled
    content check would have passed.
    strict: hash every weight instead of a 512 KB sample (~costs what packing costs).

    Reading is otherwise best-effort: a blob that does not match the weight, the shape or the
    tile configuration is ignored and the weight is packed as usual.
    """
    global _dir, _stamp, STRICT
    if strict is not None:
        STRICT = bool(strict)
    if stamp is not None:
        _stamp = str(stamp)
    if path is None:
        _dir = None
        return None
    p = os.path.abspath(os.path.expanduser(str(path)))
    os.makedirs(p, exist_ok=True)
    _dir = p
    return p


def save():
    """Write the packed weights that are still alive to the cache directory; returns a count.

    Only needed for weights that were packed before `set_dir()`: with a directory set, a weight
    is written as it is packed. `prepack()` calls this once the model has run.
    """
    if not _dir or not _lib.available():
        return 0
    ctx = _lib.default_ctx()
    lay = _layout()
    with _lock:
        items = list(_entries.items())
    saved = 0
    for _name, ent in items:
        t = ent["ref"]()
        if t is None or t._version != ent["ver"]:
            continue                  # gone, or changed since packing: the panels are old
        m = ent["meta"]
        b = t if t.is_contiguous() else t.contiguous()
        if m["stored"] is not t.dtype:
            b = b.to(m["stored"])
        blob = ctx.wcache_export(ent["key"], *m["nk"])
        if blob is None:
            continue
        try:
            _write_blob(_dir, _sample_digest(b, STRICT), m["nk"][0], m["nk"][1], m["code"],
                        m["tb"], lay, m["pp"], blob)
            saved += 1
        except OSError:
            pass
    _trim_disk()
    return saved


DEFAULT_DIR = os.path.join(os.path.expanduser("~"), ".h618_torch", "wcache")


def prepack(model, sample, dir=None, dtype=None, stamp=None, strict=None):
    """Run one inference to pack a model's weights, and keep them for the next process.

        report = h618_torch.prepack(gpt, (torch.zeros(1, 4096, dtype=torch.long),),
                                    stamp="gpt2-finetune-3")

    `sample` is one input tensor or a tuple of them; only the *weight* shapes matter, so the
    batch size does not have to be the one you will use (the packed panels do not depend on
    M). Returns {'dir', 'entries', 'saved', 'seconds'}.
    """
    from . import mode
    d = set_dir(dir or DEFAULT_DIR, stamp=stamp, strict=strict)
    args = tuple(sample) if isinstance(sample, (tuple, list)) else (sample,)
    t0 = time.perf_counter()
    with torch.no_grad(), mode.fast_mode(precision=dtype):
        model(*args)
    took = time.perf_counter() - t0
    return {"dir": d, "entries": len(_entries), "saved": save(), "seconds": round(took, 3)}


def pack(name, tensor, precision=None, transpose_b=False):
    """Explicitly (re)pack `tensor` under `name`; returns the cache key."""
    with _lock:
        _entries.pop(name, None)
    return ensure(name, tensor, precision, transpose_b)


def invalidate(tensors):
    """Mark the cached copies of these weights stale: the next use repacks them.

    The entries stay listed, so drop(), clear() and the clean-up of deleted models still
    find the memory the library holds for them.
    """
    ids = {id(t) for t in tensors}
    with _lock:
        for ent in _entries.values():
            if id(ent["ref"]()) in ids:
                ent["ver"] = None                     # matches no version counter


def _after_optimizer_step(optimizer, _args, _kwargs):
    if _entries:
        invalidate(p for group in optimizer.param_groups for p in group["params"])


# A hit is recognised by the tensor's version counter, and fused optimizers update their
# parameters without moving it. So every optimizer step also says which weights it touched.
try:
    from torch.optim.optimizer import register_optimizer_step_post_hook
except ImportError:                               # torch < 2.2
    register_optimizer_step_post_hook = None
if register_optimizer_step_post_hook is not None:
    register_optimizer_step_post_hook(_after_optimizer_step)


def drop(name):
    """Forget one cached weight."""
    with _lock:
        ent = _entries.pop(name, None)
        _refused.clear()                      # there may be room now
    if ent is not None:
        _lib.default_ctx().wcache_drop(ent["key"])
        _release_map(ent["key"])


def clear():
    """Drop the packed weights from memory (also called by h618_torch.release()).

    The blobs on disk stay: they are what the next process imports.
    """
    with _lock:
        _entries.clear()
        _refused.clear()
    if _lib.available():
        _lib.default_ctx().wcache_clear()
    _release_all_maps()                     # only after the library let go of the panels


def set_cap_mb(mb):
    """Upper bound on the total bytes the library keeps packed. A weight that would exceed it
    is not cached (nothing is evicted for it); lowering the cap keeps what is already there."""
    global CAP_MB
    CAP_MB = int(mb)
    with _lock:
        _refused.clear()
    if _lib.available():
        _lib.default_ctx().set_wcache_mb(CAP_MB)
    return CAP_MB


def info():
    """{'entries', 'mb', 'hits', 'names', 'mapped'} for memory and
    {'dir', 'files', 'disk_mb', 'disk'} for the on-disk half ('disk' counts packs, imports,
    writes and misses of this process; 'mapped' counts blobs adopted in place)."""
    st = _lib.default_ctx().stats() if _lib.available() else {}
    files, disk = [], 0
    if _dir:
        try:
            files = glob.glob(os.path.join(_dir, "*.wpack"))
            disk = sum(os.path.getsize(p) for p in files)
        except OSError:
            pass
    return {"entries": int(st.get("cache_entries", 0)) or len(_entries),
            "mb": round(int(st.get("cache_bytes", 0)) / (1 << 20), 2),
            "hits": int(st.get("cache_hits", 0)),
            "names": sorted(_entries, key=str),
            "mapped": len(_maps),
            "dir": _dir,
            "files": len(files),
            "disk_mb": round(disk / (1 << 20), 2),
            "disk": dict(_counts)}
