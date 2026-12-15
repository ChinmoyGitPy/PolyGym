"""The C++ engine compiles its enums and game data in (cpp/src/generated). They must match the Python tables."""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_generated_cpp_tables_are_current():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "cpp", "tools", "gen_tables.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, "run `python cpp/tools/gen_tables.py` and rebuild: " + r.stdout + r.stderr
