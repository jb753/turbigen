"""CPU time of the intrinsic camber line against the bernstein one.

Not a test: timings on a shared node are too noisy to assert on. Reports the
best of many repeats of

* ``dydm`` at :data:`turbigen.blade.CHORD_FRACTION`, for ``bernstein`` and
  ``intrinsic`` at orders 4 and 8, the intrinsic one both with its table
  cached and with the cache cleared before every call;
* ``Blade.evaluate_section`` on a blade whose sections take each camber type,
  its layout cache cleared between repeats.

Targets: ``intrinsic.dydm`` within three times ``bernstein.dydm``, and
``evaluate_section`` no more than 5 % slower.

    uv run python bench/camber_speed.py
"""

import time

import numpy as np

from turbigen import Config, camber
from turbigen.camber import BernsteinCamber, IntrinsicCamber
from turbigen.blade import CHORD_FRACTION

N_REPEAT = 200
TANCHI = tuple(np.tan(np.radians((-30.0, 70.0))))


def best(f, n=N_REPEAT, setup=None):
    """Return the least CPU time of `n` calls of `f`, `setup` untimed before each."""
    least = np.inf
    for _ in range(n):
        if setup:
            setup()
        t = time.process_time()
        f()
        least = min(least, time.process_time() - t)
    return least


def bench_dydm():
    print("dydm at CHORD_FRACTION [ms]")
    for order in (4, 8):
        c = np.linspace(-3.0, 3.0, order - 1)
        bern = BernsteinCamber(order=order, coeff=tuple(0.05 * c))
        intr = IntrinsicCamber(order=order, coeff=tuple(c))
        t_bern = best(lambda bern=bern: bern.dydm(CHORD_FRACTION, *TANCHI))
        t_hot = best(lambda intr=intr: intr.dydm(CHORD_FRACTION, *TANCHI))
        t_cold = best(
            lambda intr=intr: intr.dydm(CHORD_FRACTION, *TANCHI),
            setup=camber._intrinsic_table.cache_clear,
        )
        print(
            f"  order {order}: bernstein {1e3 * t_bern:.3f}, "
            f"intrinsic cached {1e3 * t_hot:.3f} ({t_hot / t_bern:.2f}x), "
            f"uncached {1e3 * t_cold:.3f} ({t_cold / t_bern:.2f}x)"
        )


def _blade(camber_dict):
    """A one-section blade in the test machine, with the camber asked for."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "tests" / "turbigen"))
    sys.path.insert(0, str(Path(__file__).parents[1] / "tests" / "reference"))
    import test_blade

    section = {
        "spf": 0.5,
        "dchi_LE": -8.0,
        "dchi_TE": 0.0,
        "camber": camber_dict,
        "thickness": test_blade.THICKNESS,
    }
    config = Config.from_dict(
        {
            "fluid": test_blade.FLUID,
            "mean_line": test_blade.MEAN_LINE,
            "annulus": test_blade.ANNULUS,
            "blades": [
                {"sections": [section], "count": {"type": "Nb", "Nb": 40}},
                test_blade.blade(),
            ],
        }
    )
    return config.design().rows[0].blade


def bench_section():
    print("Blade.evaluate_section, layout cache cleared [ms]")
    order = 4
    c = np.linspace(-3.0, 3.0, order - 1)
    cases = {
        "bernstein": {"type": "bernstein", "order": order, "coeff": list(0.05 * c)},
        "intrinsic": {"type": "intrinsic", "order": order, "coeff": list(c)},
    }
    times = {}
    for name, camber_dict in cases.items():
        bld = _blade(camber_dict)
        bld.evaluate_section(0.5)
        times[name] = best(
            lambda bld=bld: bld.evaluate_section(0.5),
            n=50,
            setup=bld._section_by_spf.clear,
        )
    cold_bld = _blade(cases["intrinsic"])

    def clear_all():
        cold_bld._section_by_spf.clear()
        camber._intrinsic_table.cache_clear()

    times["intrinsic, table uncached"] = best(
        lambda: cold_bld.evaluate_section(0.5), n=50, setup=clear_all
    )
    for name, t in times.items():
        print(
            f"  {name}: {1e3 * t:.2f} ({100.0 * (t / times['bernstein'] - 1.0):+.1f} %)"
        )


if __name__ == "__main__":
    bench_dydm()
    bench_section()
