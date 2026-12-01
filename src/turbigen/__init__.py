"""An experimental config architecture built on a single serialisation protocol.

Everything in a config file is a :class:`~turbigen.node.Node`: a frozen
dataclass that builds itself from a dict and turns back into one. Importing
this package registers the built-in fluids and designs.
"""

from turbigen import (
    bconds,
    case,
    designs,
    guess,
    iterate,
    mixout,
)
from turbigen.annulus import (
    Annulus,
    AnnulusDesign,
    AspectRatio,
    FixedAxialChord,
    ImpellerAnnulus,
    PchipAnnulus,
    RowAnnulus,
)
from turbigen.batch import Batch
from turbigen.bconds import (
    InletProfile,
    Legendre,
    Modal,
    OperatingPoint,
    Pod,
    Sampled,
)
from turbigen.blade import (
    Blade,
    BladeCount,
    BladeDesign,
    Circulation,
    DiffusionFactor,
    FixedCount,
    ReferenceLength,
    Row,
    SectionDesign,
)
from turbigen.camber import (
    BernsteinCamber,
    CamberDesign,
    CamberLine,
    CircularArc,
    ClarkCamber,
    IntrinsicCamber,
    Quadratic,
)
from turbigen.chic import Chic
from turbigen.config import Config
from turbigen.database import Database
from turbigen.design import DesignError, MeanLineDesign
from turbigen.fluid import Fluid, PerfectFluid, RealFluid
from turbigen.hmesh import H
from turbigen.iterate import Iteration, Iterator
from turbigen.job import Job, Slurm, Task, Tsp
from turbigen.machine import Machine
from turbigen.meanline import MeanLine
from turbigen.mesh import Mesher, WallSpacing
from turbigen.metric import LossBreakdown, Metric, SurfaceDissipation
from turbigen.node import Node
from turbigen.ohpmesh import OHPassage
from turbigen.post import (
    AnnulusPlot,
    CamberPlot,
    ContourPlot,
    ConvergencePlot,
    MeshPlot,
    Post,
    SectionsPlot,
    SpanwisePlot,
    SpanwiseTargetPlot,
    StationContourPlot,
    SurfacePlot,
    ThicknessPlot,
    VelocityTrianglePlot,
    YplusPlot,
)
from turbigen.result import Result
from turbigen.solver import Ember, Solver
from turbigen.spanwise import (
    SpanwiseDesign,
    StationProfile,
    VelocitySpline,
    VortexExpon,
)
from turbigen.thickness import ClarkThickness, Impeller, Taylor, ThicknessDesign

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
    "Annulus",
    "AnnulusDesign",
    "AnnulusPlot",
    "AspectRatio",
    "Batch",
    "BernsteinCamber",
    "Blade",
    "BladeCount",
    "BladeDesign",
    "CamberDesign",
    "CamberLine",
    "CamberPlot",
    "Chic",
    "CircularArc",
    "Circulation",
    "ClarkCamber",
    "ClarkThickness",
    "Config",
    "ContourPlot",
    "ConvergencePlot",
    "Database",
    "DesignError",
    "DiffusionFactor",
    "Ember",
    "FixedAxialChord",
    "ImpellerAnnulus",
    "FixedCount",
    "Fluid",
    "H",
    "Impeller",
    "InletProfile",
    "IntrinsicCamber",
    "Iterator",
    "Job",
    "Legendre",
    "LossBreakdown",
    "Machine",
    "MeanLine",
    "MeanLineDesign",
    "MeshPlot",
    "Mesher",
    "Metric",
    "Modal",
    "Node",
    "OHPassage",
    "OperatingPoint",
    "PchipAnnulus",
    "PerfectFluid",
    "Pod",
    "Post",
    "Quadratic",
    "RealFluid",
    "ReferenceLength",
    "Result",
    "Row",
    "RowAnnulus",
    "Sampled",
    "SectionDesign",
    "SectionsPlot",
    "Slurm",
    "Solver",
    "SpanwiseDesign",
    "SpanwisePlot",
    "SpanwiseTargetPlot",
    "StationContourPlot",
    "StationProfile",
    "SurfaceDissipation",
    "SurfacePlot",
    "Task",
    "Taylor",
    "ThicknessDesign",
    "ThicknessPlot",
    "Tsp",
    "VelocitySpline",
    "VelocityTrianglePlot",
    "VortexExpon",
    "WallSpacing",
    "YplusPlot",
    "bconds",
    "case",
    "guess",
    "mixout",
]
