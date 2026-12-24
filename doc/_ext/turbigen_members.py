"""Which members of a class the method pages list.

A config class is documented twice over if autodoc lists its fields: the
config reference already gives every key, its type, default and description,
generated from the same docstrings. So on a :class:`~turbigen.node.Node` the
fields and ``type`` are left out, and so is any method overriding one of its
family's base, whose documentation is the base's. What is left on a config
class is its own docstring and the methods a plugin implements or a script
calls, and the result classes (a blade, an annulus, a mean line) are listed in
full.

:data:`HIDDEN` names the few public members that other modules of turbigen
call, so cannot take an underscore, but that a user has no reason to.
"""

import dataclasses

from sphinx.ext.autodoc import ClassDocumenter

from turbigen.node import Node

HIDDEN = {
    "turbigen.annulus.RowAnnulus.section_line",
    "turbigen.blade.Blade.interpolate_swept_m",
    "turbigen.blade.Blade.interpolate_unswept_m",
    "turbigen.blade.Row.pitch_fraction_between",
    "turbigen.spanwise.SpanwiseDesign.filled",
    "turbigen.thickness.ClarkThickness.bounded_fields",
    "turbigen.thickness.ClarkThickness.order",
    "turbigen.thickness.ClarkThickness.s_ctl",
    "turbigen.thickness.ClarkThickness.tau_coeff",
    "turbigen.thickness.ClarkThickness.with_tau_coeff",
}
"""Members other modules call, by qualified name, that are left off the pages."""


def hidden(cls, name):
    """Whether member `name` of `cls` is left off its class's entry."""
    if f"{cls.__module__}.{cls.__qualname__}.{name}" in HIDDEN:
        return True
    if not (isinstance(cls, type) and issubclass(cls, Node)):
        return False
    if name == "type" or (
        dataclasses.is_dataclass(cls)
        and name in {field.name for field in dataclasses.fields(cls)}
    ):
        return True
    family = [
        base for base in cls.__mro__[1:] if issubclass(base, Node) and base is not Node
    ]
    return any(name in vars(base) for base in family)


class ClassMembers(ClassDocumenter):
    """A class entry listing only the members :func:`hidden` keeps."""

    priority = ClassDocumenter.priority + 1

    def filter_members(self, members, want_all):
        kept = super().filter_members(members, want_all)
        return [member for member in kept if not hidden(self.object, member[0])]


def setup(app):
    app.setup_extension("sphinx.ext.autodoc")
    # Sphinx 9 registers its own documenters on this event, at priority 500, so
    # ours can only replace the one for classes after that.
    app.connect(
        "config-inited",
        lambda app, config: app.add_autodocumenter(ClassMembers, override=True),
        priority=600,
    )
    return {"parallel_read_safe": True}
