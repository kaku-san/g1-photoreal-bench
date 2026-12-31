"""Compatibility entry point for the original café experiment."""
if __name__ != "__main__":
    from core.v1_audit import verify, ids  # noqa: F401
else:
    import runpy
    runpy.run_module("core.v1_audit", run_name="__main__")
