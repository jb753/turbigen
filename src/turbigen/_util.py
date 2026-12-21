"""Small helpers with no home of their own.

A table formatter for the per-row quantities the design stages log, and the
coordinate change that turns an angle into a distance. Nothing here knows
about a config, a design or a machine.
"""

import numpy as np


#
# REPORTING
#


def format_table(title, nrow, properties, col_w=8, paired=True):
    """Return a table of per-row turbomachinery quantities.

    Parameters
    ----------
    title : str
        Label for the top-left cell.
    nrow : int
        Number of blade rows, which is the number of column groups.
    properties : list of (label, values, spec)
        A row label, its values, and a format spec. With `paired`, a value per
        station fills the inlet and outlet columns and a value per row is
        centred over its pair.
    col_w : int
        Width of each value column.
    paired : bool
        Whether each row gets an inlet and an outlet column, or just one.

    """
    label_w = 14
    rows = []

    if paired:
        pair_w = col_w * 2
        header = f"{title:<{label_w}}"
        for i in range(nrow):
            header += f"{'  Row ' + str(i):^{pair_w}}"
        subheader = " " * label_w + f"{'Inlet':>{col_w}}{'Outlet':>{col_w}}" * nrow
        rows = [header, subheader]

        for label, values, spec in properties:
            row = f"{label:<{label_w}}"
            if len(values) == 2 * nrow:
                for value in values:
                    row += f"{value:{col_w}{spec}}"
            else:
                for value in values:
                    row += f"{value:^{pair_w}{spec}}"
            rows.append(row)
    else:
        header = f"{title:<{label_w}}"
        for i in range(nrow):
            header += f"{'Row ' + str(i):>{col_w}}"
        rows = [header]

        for label, values, spec in properties:
            row = f"{label:<{label_w}}"
            for value in values:
                row += f"{value:{col_w}{spec}}"
            rows.append(row)

    return "\n".join(rows)


def to_xrrt(xrt):
    """Return points `xrt`, shape (..., 3) or more, with their angle turned
    into a distance, shape (..., 3).

    :meth:`turbigen.blade.Blade.evaluate_section` reports angular position
    as `theta`, in radians, which `arc_length` cannot make a distance out of
    on its own; multiplying by radius turns the third component into
    `r * theta`, a physical length like the other two, so a curve reported this way measures true arc length rather
    than something angle dominates near the axis and distance dominates far
    from it.
    """
    xrt = np.asarray(xrt)
    r = xrt[..., 1]
    return np.stack((xrt[..., 0], r, r * xrt[..., 2]), axis=-1)
