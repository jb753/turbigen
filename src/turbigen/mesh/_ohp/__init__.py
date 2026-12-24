"""The OH passage mesher: internal, not part of the public API.

:mod:`.passage` is the mesher, ``type: ohp``, and builds each row from planes
laid out by :mod:`.plane` and smoothed by :mod:`.smooth`, closed at the inlet
and outlet by :mod:`.ends`, with a tip gap from :mod:`.gap`.
"""
