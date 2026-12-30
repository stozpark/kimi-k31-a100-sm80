"""Bundle only the Ling client and its Kimi helpers for offline transfer."""
from pathlib import Path
import sys
import zipfile

root = Path(__file__).resolve().parent
with zipfile.ZipFile(sys.argv[1], "x", compression=zipfile.ZIP_DEFLATED) as z:
    z.write(root / "greedy_diag.py", "__main__.py")
    z.write(root / "bench.py", "bench.py")
    for name in ("decode_delta.py", "stock_delta.py", "decode_trace.py"):
        z.write(root.parent / "scripts" / name, name)
