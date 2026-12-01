"""Locate the optional native libraries built by csrc/build.sh (libh618_conv.so, libh618_ops.so, libh618_train.so)."""
import ctypes, os

_HERE = os.path.dirname(os.path.abspath(__file__))
_cache = {}

def load(name, env):
    """CDLL for lib<name>.so, or None if it was not built. `env` names an override variable."""
    if name in _cache:
        return _cache[name]
    lib = None
    for p in (os.environ.get(env), os.path.join(_HERE, "lib%s.so" % name), os.path.join(_HERE, "..", "csrc", "lib%s.so" % name)):
        if p and os.path.exists(p):
            try:
                lib = ctypes.CDLL(p)
                break
            except OSError:
                lib = None
    _cache[name] = lib
    return lib
