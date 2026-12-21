"""Turbomachinery design, meshing and CFD from a single config file.

Everything in a config file is a :class:`~turbigen.node.Node`: a frozen
dataclass that builds itself from a dict and turns back into one. The names
here are what a script, a notebook or a plugin needs: loading a config and
reading its result, and the base class of each family a plugin can add to.
The alternatives within a family are chosen by their ``type:`` key and live in
their own modules.

Importing this package registers every built-in alternative, because a class
registers itself when its module is imported.
"""

# Imported for their side effect: each module registers the alternatives it
# defines, so that a ``type:`` key in a config file can find them.
from turbigen import (  # noqa: F401
    annulus,
    bconds,
    blade,
    camber,
    designs,
    fluid,
    iterate,
    job,
    mesh,
    post,
    solver,
    spanwise,
    thickness,
)
from turbigen._mesh import hmesh, ohpmesh  # noqa: F401
from turbigen.annulus import AnnulusDesign
from turbigen.bconds import InletProfile
from turbigen.blade import BladeCount
from turbigen.camber import CamberDesign
from turbigen.config import Config
from turbigen.design import DesignError, MeanLineDesign
from turbigen.fluid import Fluid, PerfectFluid, RealFluid
from turbigen.iterate import Iterator
from turbigen.job import Job
from turbigen.meanline import MeanLine
from turbigen.mesh import Mesher
from turbigen.node import Node
from turbigen.post import Post
from turbigen.result import Result
from turbigen.solver import Solver
from turbigen.spanwise import SpanwiseDesign
from turbigen.thickness import ThicknessDesign

# _version.py is generated at build time by setuptools-scm (see pyproject.toml);
# it is gitignored, so fall back to a runtime metadata lookup when running from
# an uninstalled source tree that has never been built.
try:
    from turbigen._version import __version__
except ImportError:  # pragma: no cover - only hit in a bare, unbuilt source tree
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("turbigen")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"

__all__ = [
    "AnnulusDesign",
    "BladeCount",
    "CamberDesign",
    "Config",
    "DesignError",
    "Fluid",
    "InletProfile",
    "Iterator",
    "Job",
    "MeanLine",
    "MeanLineDesign",
    "Mesher",
    "Node",
    "PerfectFluid",
    "Post",
    "RealFluid",
    "Result",
    "Solver",
    "SpanwiseDesign",
    "ThicknessDesign",
]
