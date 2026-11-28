"""Helper for this dev box: run a test script and write everything it printed to a file.

    python tests/_run_file.py tests/test_wcache.py report.txt [args...]
"""
import io
import os
import runpy
import sys
import traceback

target = sys.argv[1]
out_path = sys.argv[2]
buf = io.StringIO()
old = sys.stdout, sys.stderr
sys.stdout = sys.stderr = buf
code = 0
try:
    sys.argv = [target] + sys.argv[3:]
    runpy.run_path(target, run_name="__main__")
except SystemExit as exc:
    code = int(exc.code or 0)
except BaseException:
    traceback.print_exc()
    code = 1
finally:
    sys.stdout, sys.stderr = old
text = buf.getvalue()
with open(out_path, "w", encoding="utf-8", errors="replace") as f:
    f.write(text)
    f.write("\n[exit %d]\n" % code)
os._exit(code)
