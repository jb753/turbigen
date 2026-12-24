"""Tests for the small shared helpers in turbigen._util."""

import dataclasses

import numpy as np
import pytest

from turbigen._util import lock_arrays, lock_fields, locked_copy


@dataclasses.dataclass(frozen=True)
class _Holder:
    a: np.ndarray
    pair: tuple
    n: int = 0

    def __post_init__(self):
        lock_fields(self)


def test_a_frozen_object_locks_a_copy_and_leaves_the_caller_alone():
    a = np.arange(3.0)
    b = np.ones(2)
    held = _Holder(a=a, pair=(b, "label"))

    assert a.flags.writeable and b.flags.writeable
    assert not held.a.flags.writeable and not held.pair[0].flags.writeable
    assert held.pair[1] == "label"

    # Nothing the caller kept reaches the object
    a[0] = 99.0
    assert held.a[0] == 0.0
    with pytest.raises(ValueError, match="read-only"):
        held.a[0] = 1.0


def test_an_array_nobody_can_write_is_shared_not_copied():
    a = np.arange(3.0)
    a.setflags(write=False)
    assert locked_copy(a) is a

    # A read-only view can still be written through its base, so is copied
    view = np.arange(3.0)[:2]
    view.setflags(write=False)
    assert locked_copy(view) is not view


def test_lock_fields_can_lock_in_place():
    @dataclasses.dataclass(frozen=True)
    class InPlace:
        a: np.ndarray

        def __post_init__(self):
            lock_fields(self, copy=False)

    a = np.arange(3.0)
    held = InPlace(a=a)
    assert held.a is a
    assert not a.flags.writeable


def test_lock_arrays_reaches_into_nests():
    nest = {"x": [np.zeros(2), (np.ones(1),)]}
    lock_arrays(nest)
    assert not nest["x"][0].flags.writeable
    assert not nest["x"][1][0].flags.writeable
