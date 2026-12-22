"""Tests that the shipped examples still describe a machine.

The examples are documentation, and documentation that no longer loads is worse
than none: it is what a new user types first. They went stale unnoticed through
the config rewrite precisely because nothing here read them --- every key that
was renamed, removed or turned into a ClassVar left them a little further from
running, and the first sign of it was the documentation build producing nothing.

Designing is where the line is drawn. It is pure numpy and costs milliseconds,
so the whole set can be checked on every commit, and it exercises what actually
rots: the schema, the ``type:`` names, and the arithmetic each design stage does
with the values. What it deliberately does not check is meshing or solving,
which cost minutes; `doc/generate_examples.py` runs those, and the documentation
shows the result.

Test cases:
- test_there_are_examples: the glob would otherwise pass by finding nothing
- test_an_example_designs: every example loads and designs
- test_an_example_restates_no_default: every line of one says something
"""

import copy
from pathlib import Path

import pytest
import yaml

from turbigen import Config
from turbigen._run import plugins

EXAMPLES = sorted((Path(__file__).resolve().parents[2] / "examples").glob("*.yaml"))


def test_there_are_examples():
    assert EXAMPLES


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_an_example_designs(path):
    """Load one example and design it, as far as its config goes.

    `design` runs every stage the config describes and stops there, so an
    example with no blades is not required to grow any: what is under test is
    that the file says something the current code understands.
    """
    machine = Config.from_file(path).design()

    assert machine.mean_line is not None


def _paths(value, path=()):
    """Where every key of a nested config is."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield (*path, key)
            yield from _paths(child, (*path, key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _paths(child, (*path, i))


def _without(data, path):
    # Copied down the path, so a key is dropped from one user of an anchor alone
    data = copy.copy(data)
    node = data
    for key in path[:-1]:
        node[key] = copy.copy(node[key])
        node = node[key]
    del node[path[-1]]
    return data


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_an_example_restates_no_default(path):
    """An example shows what its case needs, so a key that leaves the config as it
    was when dropped is one a reader is told to think about for nothing."""
    # A config read from a dict has no path to look for its plugins from
    plugins.discover(path.parent)
    data = yaml.safe_load(path.read_text())
    whole = repr(Config.from_dict(copy.deepcopy(data)))

    restated = []
    for key in _paths(data):
        try:
            same = repr(Config.from_dict(_without(data, key))) == whole
        except Exception:  # A required key, refused in whatever way its type does
            continue
        if same:
            restated.append(".".join(map(str, key)))
    assert not restated, f"{path.name} restates defaults: {restated}"
