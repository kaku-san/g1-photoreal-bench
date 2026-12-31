"""Compatibility entry point for the original café experiment."""
if __name__ != "__main__":
    from core.v1_scene import DST, HERE, SRC, W, Z, build, model  # noqa: F401
else:
    import runpy
    runpy.run_module("core.v1_scene", run_name="__main__")
