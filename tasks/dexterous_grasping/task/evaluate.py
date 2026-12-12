"""Run the native evaluator in this process (the experiments forwarded this call to a sandboxed
simulation service; arguments and behaviour of evaluate_native.py are unchanged)."""
import runpy, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
runpy.run_path(str(Path(__file__).resolve().parent / 'evaluate_native.py'), run_name='__main__')
