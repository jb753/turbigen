"""Tests for the data a plot is drawn from.

What a `PlotData` may hold is narrow so that any of them can be kept and read
back without knowing which plot made it; these check that the narrowing is
enforced, at class definition for the annotations and at construction for the
values.
"""

import json

import numpy as np
import pytest

from turbigen.post._plotdata import PlotData, from_plain, to_plain


class Leaf(PlotData):
    y: np.ndarray
    label: str


class Tree(PlotData):
    x: np.ndarray
    scale: float
    count: int
    on: bool
    leaves: tuple[Leaf, ...]


def tree(**kwargs):
    fields = {
        "x": np.linspace(0.0, 1.0, 5),
        "scale": 2.0,
        "count": 3,
        "on": True,
        "leaves": (Leaf(y=np.ones(2), label="a"),),
    }
    return Tree(**{**fields, **kwargs})


#
# ANNOTATIONS ARE CHECKED WHEN THE CLASS IS DEFINED
#


@pytest.mark.parametrize(
    "annotation",
    [list, dict, object, "float | None", "tuple[float, ...]", "tuple[Leaf, Leaf]"],
)
def test_a_field_of_another_type_is_refused_at_definition(annotation):
    with pytest.raises(TypeError, match="must be np.ndarray"):
        type(
            "Bad",
            (PlotData,),
            {"__annotations__": {"value": annotation}, "__module__": __name__},
        )


def test_subclassing_makes_a_frozen_keyword_only_dataclass():
    data = tree()
    with pytest.raises(AttributeError):
        data.scale = 1.0
    with pytest.raises(TypeError):
        Leaf(np.ones(2), "a")


#
# VALUES ARE CHECKED AND CONVERTED WHEN AN INSTANCE IS BUILT
#


def test_an_array_is_copied_and_read_only():
    x = np.linspace(0.0, 1.0, 5)
    data = tree(x=x)

    x[0] = 99.0
    assert data.x[0] == 0.0
    with pytest.raises(ValueError, match="read-only"):
        data.x[0] = 1.0


def test_an_array_like_becomes_an_array():
    assert isinstance(tree(x=[1.0, 2.0]).x, np.ndarray)


@pytest.mark.parametrize(
    "value", [np.array(["a", "b"]), np.array([object()]), "abc", None, [[1.0], [1.0, 2.0]]]
)
def test_an_array_that_is_not_numbers_is_refused(value):
    with pytest.raises(TypeError, match=r"Tree\.x must be an array"):
        tree(x=value)


def test_numpy_scalars_become_python_scalars():
    data = tree(scale=np.float32(2.5), count=np.int64(4), on=np.bool_(False))
    assert type(data.scale) is float
    assert type(data.count) is int
    assert type(data.on) is bool


@pytest.mark.parametrize(
    "field, value",
    [
        ("scale", True),
        ("scale", "2.0"),
        ("scale", None),
        ("count", 2.0),
        ("count", False),
        ("on", 1),
        ("leaves", None),
        ("leaves", (Leaf(y=np.ones(2), label="a"), "b")),
    ],
)
def test_a_value_that_does_not_fit_is_refused_naming_the_field(field, value):
    with pytest.raises(TypeError, match=rf"Tree\.{field}"):
        tree(**{field: value})


def test_a_list_of_members_becomes_a_tuple():
    data = tree(leaves=[Leaf(y=np.ones(2), label="a")])
    assert isinstance(data.leaves, tuple)


#
# EQUALITY IS BY VALUE
#


def test_equal_values_compare_equal_with_nan_equal_to_nan():
    x = np.array([0.0, np.nan, 1.0])
    assert tree(x=x) == tree(x=x.copy())


@pytest.mark.parametrize(
    "change",
    [
        {"x": np.linspace(0.0, 1.0, 6)},
        {"x": np.linspace(0.0, 1.0, 5).astype(np.float32)},
        {"scale": 2.5},
        {"leaves": ()},
        {"leaves": (Leaf(y=np.ones(2), label="b"),)},
    ],
)
def test_any_difference_compares_unequal(change):
    assert tree() != tree(**change)


def test_plot_data_is_not_hashable():
    with pytest.raises(TypeError):
        hash(tree())


#
# WRITTEN AS JSON, AND READ BACK FROM THE ANNOTATIONS
#


class Holder(PlotData):
    """Members that hold nothing but tuples, which an empty one leaves bare."""

    trees: tuple[Tree, ...]


class Outer(PlotData):
    holders: tuple[Holder, ...]


class Pair(PlotData):
    """A part with parts of its own, held directly rather than in a tuple."""

    first: Leaf
    second: Leaf


def round_trip(data):
    text = json.dumps(to_plain(data), allow_nan=False)
    return from_plain(type(data), json.loads(text))


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"x": np.array([0.0, np.nan, 1.0])},
        {"x": np.arange(6.0).reshape(2, 3)},
        {"x": np.zeros(0)},
        {"x": np.array(2.5)},
        {"x": np.array([True, False])},
        {"x": np.array([1, 2, 3])},
        {"leaves": ()},
        {"leaves": (Leaf(y=np.ones(2), label="a"), Leaf(y=np.zeros(3), label=""))},
    ],
)
def test_a_round_trip_through_json_changes_nothing(change):
    data = tree(**change)
    assert round_trip(data) == data


def test_scalars_come_back_as_python_scalars():
    data = round_trip(tree())
    assert type(data.scale) is float
    assert type(data.count) is int
    assert type(data.on) is bool
    assert type(data.leaves[0].label) is str


def test_a_member_holding_only_empty_tuples_survives():
    data = Outer(holders=(Holder(trees=()), Holder(trees=(tree(),))))
    assert round_trip(data) == data


def test_a_part_held_directly_survives():
    data = Pair(first=Leaf(y=np.ones(2), label="a"), second=Leaf(y=np.zeros(1), label="b"))
    assert round_trip(data) == data


def test_plain_data_is_keyed_by_field_name():
    assert to_plain(tree()) == {
        "x": [0.0, 0.25, 0.5, 0.75, 1.0],
        "scale": 2.0,
        "count": 3,
        "on": True,
        "leaves": [{"y": [1.0, 1.0], "label": "a"}],
    }


def test_floats_are_rounded_to_significant_figures():
    x = np.array([1.0 / 3.0, 2.0e5 / 3.0, -1.0e-9 / 3.0])
    assert to_plain(tree(x=x))["x"] == [0.333333, 66666.7, -3.33333e-10]


def test_floats_come_back_as_float64():
    """Whatever they were written from: JSON keeps no dtype."""
    data = round_trip(tree(x=np.arange(4, dtype=np.float32)))
    assert data.x.dtype == np.float64


def test_not_finite_is_written_as_null_and_read_as_nan():
    data = tree(x=np.array([np.nan, np.inf]), scale=np.nan)
    plain = to_plain(data)
    assert plain["x"] == [None, None]
    assert plain["scale"] is None

    back = round_trip(data)
    assert np.isnan(back.x).all()
    assert np.isnan(back.scale)


@pytest.mark.parametrize(
    "edit, name",
    [
        (lambda plain: plain.pop("count"), "count"),
        (lambda plain: plain.update(renamed=1), "renamed"),
    ],
)
def test_a_field_missing_or_unknown_fails_naming_it(edit, name):
    plain = to_plain(tree())
    edit(plain)
    with pytest.raises(TypeError, match=name):
        from_plain(Tree, plain)
