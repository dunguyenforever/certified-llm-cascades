"""Run the test suite without pytest:  python tests/run_all.py   (pytest also works: python -m pytest)."""
import importlib
import os
import sys
import time
import traceback

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.dirname(here))

failed = 0
for mod in ("test_exact", "test_validity_mc", "test_pipeline", "test_keypool", "test_shared_rows"):
    m = importlib.import_module(mod)
    for name in sorted(n for n in dir(m) if n.startswith("test_")):
        t0 = time.time()
        try:
            getattr(m, name)()
            print(f"PASS {mod}.{name} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL {mod}.{name}", flush=True)
            traceback.print_exc()
print("all passed" if not failed else f"{failed} failed")
sys.exit(1 if failed else 0)
