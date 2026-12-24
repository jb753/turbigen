"""Measuring a solved grid: internal, not part of the public API.

What the solve produced, read back off the grid: the traverse planes it is
cut at (:mod:`.cuts`), those planes mixed out into a mean line
(:mod:`.mixout`), the flow on the blade surfaces and the sections through them
(:mod:`.surfaces`), and the loading read off a section (:mod:`.loading`).
The iterators, the post-processors and the run pipeline all ask these
questions, so the answers live here rather than in any one of them.
"""
