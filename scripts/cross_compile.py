"""Build the upstream kernels with hoisted local functions on Apple Silicon using the wheel's dylib."""

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import mujoco

root = Path(__file__).resolve().parents[1] / ".cache/cbwbt_blog/code_cross"
sys.path[:0] = [str(root), str(root / "controller")]
from cbwbt import plant
from controller import Controller

if sys.platform == "darwin":
    src = [root / "controller" / p for p in ("plan.c", "estimator.c", "robot.h")]
    key = hashlib.sha256(b"".join(p.read_bytes() for p in src)).hexdigest()[:16]
    v, u = plant.build().nv, len(plant.DRIVEN)
    lib = root / "controller" / f"kernel.{mujoco.__version__}.{key}.{v}.{u}.so"
    pkg = Path(mujoco.__file__).parent
    if not lib.exists():
        # GCC inner functions capture these parameters. Pass them explicitly on Clang.
        code = src[1].read_text()
        for name, params, args in [
            ("lim", "mjModel *model, Body R", "model, R"),
            ("align_yaw", "Sample *sample", "sample"),
            (
                "imu_velocity",
                "double *qvel, double *arm, double *orientation",
                "qvel, arm, orientation",
            ),
        ]:
            match = re.search(r"    void " + name + r"\(.*?\n    }", code, re.DOTALL)
            body = match.group().strip().replace(name + "(", name + "(" + params + ", ")
            code = code.replace(match.group(), "").replace(
                name + "(", name + "(" + args + ", "
            )
            code = code.replace(
                "int f(mjModel", "static inline " + body + "\nint f(mjModel"
            )
        compat = root.parent / lib.with_suffix(".c").name
        compat.write_text(code)
        subprocess.run(
            [
                "clang",
                "-Wno-unknown-attributes",
                "-O3",
                "-mcpu=native",
                "-ffast-math",
                f"-DV={v}",
                f"-DU={u}",
                "-dynamiclib",
                "-fPIC",
                "-I",
                pkg / "include",
                "-I",
                lib.parent,
                src[0],
                compat,
                next(pkg.glob("libmujoco.*dylib")),
                f"-Wl,-rpath,{pkg}",
                "-lm",
                "-o",
                lib,
            ],
            check=True,
        )
Controller(plant.build())
print(os.environ["CBWBT_ROBOT"], plant.TABLE["total_mass"])
