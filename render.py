"""Compatibility entry point for the original café experiment."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parent/"studio/v1_render.py"), run_name="__main__")
