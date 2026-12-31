"""Compatibility entry point for the original café experiment."""
if __name__ != "__main__":
    from studio.v1_compose import compose, font  # noqa: F401
else:
    import runpy
    runpy.run_module("studio.v1_compose", run_name="__main__")
