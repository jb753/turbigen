# OH passage mesher: rewriting the coarse smoothing

Working notes of 2026-12-16 and 17, kept for what was tried and why. What came of them
is the passage mesher: `ohpmesh.py`, `ohpsmooth.py`, `ohpends.py` and `ohpgap.py` in
`src/turbigen`, on ember's `_ohmesh`. The scripts named here, `ohp_coarse.py`,
`ohp_stack.py`, `ohp_ends.py` and `ohp_tip.py`, went when their code moved there, and are
in the history of `bench`, as "today's" mesher is in that of `ohpmesh.py`.

## Where it stands

What the mesher does, in order. Where the notes further down differ, this is right.

1. One layout a row: corners and cell counts from five spans, used at every one.
2. 17 sections, each with half as many cells each way as the mesh, all from scratch.
   Over and over, each is swept 50 times and drawn 30% of the way to the mean of its
   neighbours, with one Anderson mixing for all, until none moves. In the sweeps, the
   blade's nodes are spaced, squared to the blade and, for a tip gap, drawn level; the
   corners of the O block are evened; and its lines go to the length its cells fill.
3. Then a polish of the cells under 45 deg. A row with a tip gap is smoothed again with
   no matching if a section, refined, has a corner under 30 deg.
4. Every plane's nodes on splines through the sections, each cell split in two each way,
   and the O block's lines spaced to the wall.
5. Ducts extruded to the inlet, outlet or mixing plane; tip gap blocks searched for.

`bench/ohp_rows.py -n 96` on 2026-12-17, y+ 30: 185 random rows and stages, 272 rows, two
in three of them never seen while it was tuned. Seven more designs are left out, whose
blades come within 5% of a pitch of each other.

| Of each row | Tuned on, 89 rows | Never seen, 183 rows |
|---|---|---|
| Worst corner, median and lowest [deg] | 41, 32 | 41, 22 |
| Rows under 30 deg | 0 | 3 |
| Share of wall cells within 20%, median and least | 0.98, 0.87 | 0.98, 0.88 |
| Growth off the blade, 95% of lines, median and most | 1.25, 1.40 | 1.24, 1.44 |
| Largest step between cells, median and most | 1.6, 2.6 | 1.6, 3.1 |
| Sharpest kink up the span, median and most [deg] | 2, 11 | 2, 17 |
| Worst corner in the tip gap, lowest [deg] | 44 | 43 |

No cell is folded, and all 64 rows of `bench/ohp_sweep.py` pass too. The 22 deg is
`comp_068_stator`, in the lowest 3% of span, where the pitch is a quarter of a chord. A
rotor takes 9 to 13 s, where the mesher before took 35 to 60.

`tests/turbigen/test_ohpmesh_quality.py` holds five hard cases to what they are now, in all
of these measures. Any comparison wants all of them: on 2026-12-17 a wall cell half the
size asked for, and then steps of 3.5, each went unseen while only corners were looked at.

## Aim

The coarse blade-to-blade grid should be good when the smoothing ends, not
rescued by the polish afterwards. Four things to have at once:

1. Skew: worst cell corner over 30 deg on every section, with no polish.
2. Clustering round the leading and trailing edges kept.
3. No large steps in cell size along the blade.
4. Grid lines square to the wall, at least over the first coarse cell. Some lean
   above that is accepted.

On sections alone, the first three are now nearly met, with a pull to the
corners, a pull to the spacing wanted, and full settling. The fourth is met over
the first coarse cell only, and looks limited by the layout of the blocks.

## Why

All 64 rows of the mesh sweep pass its 20 deg limit today, but 9 have a main
passage corner under 30 deg, and 11 more sit between 30.0 and 30.5. That is the
polish lifting them to its own threshold. Before it, with today's settings:

| Rows with a main passage corner | Swept planes, no polish | Final mesh |
|---|---|---|
| under 30 deg | 49 | 9 |
| under 20 deg | 34 | 0 |
| under 15 deg | 21 | 0 |

Tuning against the final mesh mostly tuned the polish, and every heuristic
tried moved some rows up and others down.

## What the mesher does now, up to the coarse grid

Once per row, at mid-span:

1. Block extents, O block thickness (0.1 of pitch, at most 0.09 of chord).
2. The four O block corners by a geometric rule at hub and casing, averaged,
   and kept as the same fractions of the perimeter at every span.
3. Coarse cell counts. With the tip gap matched node for node, the counts are
   alike on both sides of the blade at every span.

On each plane:

4. Blade nodes between the corners, by curvature.
5. An algebraic grid, often folded.
6. 1,500 elliptic sweeps with the blade nodes sliding.
7. Nodes near the leading edge, and towards a matched tip, put back where they
   started; ratio of neighbouring gaps limited.
8. Up to 3,500 sweeps with the blade nodes held, with a direct correction every
   30.
9. Polish of cells under 32 deg.

Only 17 planes are smoothed (about 34 on a matched row); the rest are
interpolated, then everything is refined, respaced and polished again.

## Findings

### The sliding was stopped at about its worst point

Each sweep moves every blade node to the foot of the perpendicular from the
node outside it. This does converge, to single precision round-off, but in
15,000 to 50,000 plain sweeps. On the way the grid gets worse before it gets
better. `turb_011_rotor` at mid-span:

| Sweeps | 187 | 1,232 | 4,328 | 15,199 | 100,000 |
|---|---|---|---|---|---|
| Worst corner [deg] | 24 | 13 | 21 | 41 | 41 |

The mesher stops at 1,500. Doubling the count looked useless for the same
reason: it was still in the dip.

### Anderson mixing makes settling affordable

Taking 50 sweeps as one step of a fixed point iteration, and mixing the last 10
steps, settles most sections in 2,000 to 4,000 sweeps, a few seconds each on one
thread with the pull to the spacing done in Python.

Blade nodes have to be mixed by arc length round the blade. Mixed by coordinates
they leave the blade where it curves tightly, and are put back a little elsewhere
each time: the trailing edge then never settled, and the disturbance travelled
along the blade, on 6 of 192 sections and the compressor cascade's hub.

It stops when no node moves more than 1e-4 of a cell per sweep, or when the moves,
under 1e-3, have not shrunk by a tenth in 1,000 sweeps: round-off then keeps a few
nodes moving. On the rung 4 setup that ends all 192 sections, 12 by the second
test, at 2,200 sweeps typically and 13,651 at most, with the worst corner within
1 deg of sweeping on. On the two radial bench hubs, also stopped by the second
test, it is 2.5 to 2.7 deg lower than before.

### Tip matching does most of the damage on rotors

Same 32 rotors, today's smoothing, before the polish:

| | Matched | Not matched |
|---|---|---|
| Typical worst corner [deg] | 11.8 | 24.9 |
| Rotors under 20 deg | 26 | 8 |
| Poor cells | 0.72% | 0.05% |

Not matched is better on all 32. Its weakness is the gap itself, whose worst
corner averages 28.6 deg against 35.7.

### Some skew is inevitable, but little of it

The steeper the blade angle the worse the settled grid (rank correlation -0.69
with the largest metal angle), because lines joined across the pitch cannot be
square to a steep blade. Turning, pitch to chord and, on the stators, twist
matter much less.

## Experiments on isolated sections

`bench/ohp_coarse.py` smooths one section at a time, with its own corners and
counts, not matched at the tip, in one sliding stage, with no polish. 64 rows at
2, 50 and 98% span, 192 sections, take about 20 s on 16 cores.

    uv run python bench/ohp_coarse.py turb_008_rotor --extras corner orth \\
        --spacing 3 --spacing-mid 0.3 --mesh er_coarse=1.15 \
        --counts max --corners mean --even 0.3 0.3 8 \
        --mesh cor_fac=0.7 --mesh cor_fac_mid=0.7
    uv run python bench/ohp_coarse.py turb_008_rotor --history -n 50000

"Poor" is the share of cells with a corner under 30 deg.

| Setup | Median worst corner | Under 30 | Under 20 | Lowest | Poor |
|---|---|---|---|---|---|
| Today's mesher, before its polish | 29.0 | 102 | 51 | 0.1 | 0.44% |
| Plain, stopped at 1,500 sweeps | 14.7 | 181 | 128 | - | 0.23% |
| Plain, settled | 31.7 | 81 | 21 | 5.5 | 0.034% |
| + pull to the corners | 43.1 | 10 | 2 | 17.7 | 0.005% |
| **+ pull to the corners, first line square** | **43.2** | **10** | **2** | **17.8** | **0.005%** |
| as above, and lines beyond squared (`taper`) | 41.7 | 15 | 0 | 20.4 | 0.005% |
| as above, and O block cells floored | 40.2 | 35 | 9 | 9.7 | 0.014% |
| Bold row, `turn_max` 4 not 10 deg | 46.0 | 4 | 0 | 21.3 | 0.001% |

Today's easing of the slide near the blade edges is harmful: added to plain
smoothing the median falls to 22.2, neighbouring blade gaps step by up to 49,
and 69 of 192 sections never settle. The pull to the corners is not sensitive to
its reach (8 to 24 nodes) or to weakening (`cor_fac` 0.7), but at 0.3 it blows
up.

Plots: `ohmesh_plots/coarse_rung2.pdf`.

Seven of the ten sections still under 30 are compressor rotors, and all seven
have only 4 or 5 coarse cells along the passage sides, where two O block corners
nearly meet. That points at the corner rule.

## Quality at the blade with no pull to the spacing

For the bold row above, settled, over the 192 sections.

**Edge clustering is being lost.** Cell size at the edge against the size asked
for at the start:

| | Median | 90% | Worst |
|---|---|---|---|
| Leading edge | 1.7x | 2.3x | 4.3x |
| Trailing edge | 1.2x | 1.4x | 1.7x |
| Anywhere on the blade | 2.2x | 2.7x | 3.9x |

The blade turns about 20 deg per coarse cell at its sharpest, 34 at worst,
against 11 at the start.

**Steps along the blade are few but large.** The worst ratio between neighbouring
gaps is 1.8 on a typical section and 2.2 at most. Only about 2% of gaps step by
more than 1.3. The algebraic grid starts with steps as large (1.8 typical, 4.5
worst), so part of this is how nodes are placed, not the smoothing.

**Lines are square at the wall, not further out.** Angle off the wall normal,
the worst line of a typical section:

| Coarse cell | At the wall | Quarter of the way out | Half | Outermost |
|---|---|---|---|---|
| Bold row | 2 deg | 20 | 41 | 56 |
| with `taper` | 1 deg | 23 | 51 | 65 |

Sliding alone already gives the first figure. `taper`, meant to square the lines
beyond, does not: it makes the worst lines worse. The worst lines are few: 95%
of them are within 10 deg at a quarter of the way out and 22 at half.

## Spacing and squareness: what was tried

A blade node has one freedom, its place along the blade. Sliding spends it on
making the line square, which leaves nothing to set the spacing, so nodes drift
off the edges. Holding nodes to keep the spacing gives the squareness up, and
switching from one to the other makes the steps. Today's mesher limits the ratio
of neighbouring gaps once, after sliding, and then holds the nodes.

### A pull to the spacing wanted, with no node tied to an edge

The cell wanted is a function of place on the blade, not of node. Blade nodes
balance two pulls: to the foot of the perpendicular from the node outside, and to
gaps that are all the same multiple of the cell wanted where they are. Solved
round the ring together, as

    least of  sum (c_i - foot_i)^2 + w sum (d_i+1 - d_i)^2

with `c` counted in cells wanted and `d` the departure from an even count. The
second term fixes the gaps relative to one another but not where the ring sits,
so the blade can turn under the O block, and whichever nodes are at the leading
edge are drawn together there. In the foot's sweep `orth` must be off, or the foot
is always where the node already is.

It settles as fast as plain sliding or faster, and at `w = 0` reproduces it.
With the pull to the corners and the first line square, cells wanted growing at
1.15 (`er_coarse`) not 1.3:

| Pull, at the edges / mid-blade | 0 | 0.3 | 1 | 3 | **3 / 0.3** | 10 / 0.3 |
|---|---|---|---|---|---|---|
| Median worst corner [deg] | 45.1 | 45.4 | 44.3 | 42.0 | **43.6** | 42.4 |
| Sections under 30 deg | 5 | 2 | 4 | 8 | **5** | 10 |
| Leading edge cell / wanted, median | 1.61 | 1.42 | 1.27 | 1.13 | **1.16** | 1.06 |
| the same, worst | 2.59 | 2.08 | 1.63 | 1.34 | **1.39** | 1.18 |
| Trailing edge cell / wanted, worst | 2.00 | 1.75 | 1.46 | 1.26 | **1.29** | 1.15 |
| Largest cell / wanted, worst | 5.1 | 3.0 | 2.3 | 1.8 | **3.0** | 3.2 |
| Ratio of neighbouring gaps, median | 1.74 | 1.48 | 1.33 | 1.24 | **1.24** | 1.18 |
| the same, worst | 2.22 | 1.66 | 1.54 | 1.29 | **1.29** | 1.32 |
| Lines over 20 deg off square, 2% chord up | 7.5% | 7.9% | 9.4% | 13.7% | **10.6%** | 18.5% |

No section is under 20 deg in any of these. With growth of 1.3 and a uniform
pull, 10 or more costs skew quickly: 61 sections under 30 at 10, 103 at 100.

**Chosen: 3 at the edges, 0.3 between,** fading over 8% of the perimeter.

### Squareness further out

The first coarse cell, about 0.9% of chord, is square to about 3 deg. Above it
lines lean, mostly by an amount set at the O block's outer face, where they join
the passage block's across the pitch. Even with free sliding 7.5% of lines lean
over 20 deg at 2% of chord.

- **Source term from the blade's own spacing** (Thomas and Middlecoff's, faded
  across the O block): lean 34 to 30 deg on one section, so clustering is not
  what makes them lean.
- **Feedback on the source to take the lean out:** blew up.
- **Second line squared fully:** median corner 42 to 30 deg, 91 sections under 30,
  69 unsettled, and more lean at 2% of chord, not less, as it moves outwards.
  Squared halfway: 37 deg, 43 under 30.

So the lean can be moved but not removed without changing the blocks outside, and
pushing it outwards soon costs more skew than it is worth.

Accepted as it is: the cells nearest the wall are square, and the rest is the
price of matching across the pitch.

## Rung 3: the same cell counts at every span

Each section keeps its own corners but shares the coarse counts of its row: the
most any of five spans asks for along each piece ("max"), or mid-span's ("mid").

| 192 sections | Own counts | Max | Mid |
|---|---|---|---|
| Median worst corner [deg] | 43.6 | 43.6 | 43.0 |
| Under 30 deg | 5 | 5 | 9 |
| Under 20 deg | 0 | 0 | 2 |
| Lowest [deg] | 22.4 | 25.8 | 19.6 |
| Leading edge cell / wanted, worst | 1.39 | 1.34 | 1.35 |
| Ratio of neighbouring gaps, worst | 1.29 | 1.27 | 1.34 |
| Lines over 20 deg off square, 2% chord up | 10.6% | 10.2% | 11.1% |
| Not settled in 20,000 sweeps | 6 | 13 | 6 |

Sharing counts costs nothing, taking the most asked for: 5% more cells round the
blade on a typical section, 84% at most. Of the 13 sections not settled
10 are of compressor rotors, and none is under 30 deg. The five that are under 30
are all the hub sections of stators.

Those five have 1 to 13 cells under 30 deg of about 10,000, all beside an O block
corner, mostly the one by the leading edge, where five blocks meet and the
passage is narrow. The mesher's coarse polish as it is clears every one, to 33 to
35 deg, moving 56 to 231 nodes by at most 0.6 of a cell. That is what the polish
is for, so a light one stays at the end, and the swept grid is judged by whether
its poor cells are few and beside a corner, not by having none.

## Rung 4: the same corners at every span

The O block corners start at the same fractions of the way round the blade at
every span, with the counts shared as in rung 3. The fractions are the mesher's
rule at mid-span, the mean of hub and casing (as the mesher does), or the mean of
five spans. How the blocks join is found once, at mid-span, as the mesher does:
found on each section it can go wrong where the starting grid is badly folded.

| 192 sections | Own corners | Mid-span | Hub and casing | Mean of five |
|---|---|---|---|---|
| Median worst corner [deg] | 43.6 | 43.2 | 44.0 | 43.3 |
| Under 30 deg | 5 | 7 | 8 | 6 |
| Under 20 deg | 0 | 1 | 2 | 1 |
| Lowest [deg] | 25.8 | 17.5 | 0.5 | 19.7 |
| Ratio of neighbouring gaps, worst | 1.27 | 1.40 | 3.78 | 1.37 |

(Hub and casing: 189 sections, run before the joins were taken from mid-span.)

**Chosen: the mean of five spans.** The coarse polish clears all six sections it
leaves under 30 deg, to 32 to 35 deg, moving nodes by at most 1.1 cells.

**The settled grid hardly depends on where the corners start.** Of 60 sections
given the same counts by two choices of corner, the blade nodes came out in the
same places, to 0.001 of a chord on nine in ten. Corners have only to be near
enough for the sweeps to unfold the start, and to set the counts.

**Twist costs little, and the blade does turn under the grid.** From hub to casing
the index at the leading edge changes by 2 nodes on a typical turbine row and 5
on a compressor, 53 at most. Between planes 3% of span apart, the most the mesh
has, a spanwise line at the nose moves by 0.03 of the nose radius on a typical
row. It is over a quarter of it on one row only: `comp_015_rotor`, at 1.3 near
the hub, whose stagger goes from +29 to -62 deg. Its nose would be cut into
facets there without closer planes.

## The O block's corners: even angles

Five lines meet at each corner of the O block, so the best they can do is 72 deg
apart. With the fixed pull to the corners the five angles ran from 37 to 122 deg
on the worst of six sections looked at, and every step over 1.3 on the O block's
outer face was within three nodes of a corner.

Instead of only drawing nodes in, the grid round each corner is turned and
stretched towards five lines at even angles and of even length, a share of the
way every five sweeps, fading out over the rings round it (`--even`). With it the
old pull can be weaker. All 192 sections, `--even 0.3 0.3 8` and `cor_fac` 0.7:

| | Pull alone | Even angles |
|---|---|---|
| Median worst corner [deg] | 43.4 | **62.0** |
| Under 30 / 40 / 45 deg | 6 / 57 / 113 | 1 / 1 / 2 |
| Lowest, and once polished [deg] | 20.6, 31.7 | 22.7, 40.8 |
| Step on the outer face, median, worst | 1.68, 2.46 | 1.18, 1.36 |
| Step along the blade, median, worst | 1.23, 1.37 | 1.23, 1.82 |
| Leading edge cell / wanted, worst | 1.34 | 1.33 |

191 sections are better by over 2 deg and none worse. The one under 40 deg is the
hub of `comp_015_rotor`, which does not settle either.

On 8 cases, two of them radial: fading over 12 rings folds `comp_002_rotor`, whose
corners are 7 cells apart; over 5 it does half the good; without the old pull at
all the outer step is 1.4 not 1.2. The radial turbine at 98% span is the one
section worse, 39.9 to 34.8 deg.

Tried on the way:

- **O block thickness, to start:** no effect, the smoothing sets it. The number of
  coarse cells across it does: 1.3 times the base count not 2 makes it thinner, and
  3 or 4 times makes it thicker and more skewed.
- **A pull evening the spacing along the whole outer face:** steps from 1.68 to
  1.48 and little else, as they are only at the corners.
- **A weaker pull to the corners, nothing else:** steps from 1.68 to 1.41 at
  `cor_fac` 0.7, but skew soon goes: 34 deg at 1.0.
- **Coarse cell size from mid-span, as the mesher does:** on the radial turbine's
  hub, 32 deg to 15. Each section needs its own.

## The moves in Fortran

`ember.elliptic.settle_sweeps` makes the sweeps with the pull to the spacing and
the evening of the corners between them, in `ember._meshfort`. It matches the
Python it replaces to a thousandth of a cell, and a section settles in about a
third of the time.

Comparing the two found a fault in the bench script: the sweeps still kept the
least gap between blade nodes set from where they started, which shoves them about
once the blade has turned under the grid. Without it all 192 sections settle, in
4,801 sweeps at most, none is under 43 deg, and the hub of `comp_015_rotor` goes
from 22.7 to 52.8 deg. It had looked like the limit of what twist allows.

## Refinement

The finished sections refined by the mesher's own refinement are all 30 deg or
better on 8 cases, but splitting each cell in two by a monotone cubic through the
node numbers does as well, with none of its respacing at corners.

**The coarse grid was nearly as fine as the refined one.** Its cells are sized from
meridional chord and the refined ones from true chord, so on a staggered blade
mid-chord they are smaller; then the edges and the slower growth add more.

So now (`--half --refine --polish`, `polish_below` 45):

1. Coarse counts half the refined ones each way, and even, so every refined block
   is a multiple of four cells. The evening of the corners fades over 4 rings not
   8, the same distance.
2. One settling, then the coarse polish of cells under 45 deg.
3. Every cell split in two each way, the blade nodes put back on the blade, the O
   block in pieces between its corners.
4. The lines across the O block spaced from the wall cell, at one growth rate each.

| 24 sections, 8 cases | No polish | Polish under 45 |
|---|---|---|
| Coarse worst corner, median, lowest [deg] | 53.9, 37.3 | as left |
| Refined worst corner, median, lowest [deg] | 45.2, 32.4 | 45.4, 37.8 |
| Step along the blade, median, worst | 1.24, 1.33 | 1.24, 1.33 |
| Step anywhere but across the O block | 1.44, 1.55 | 1.44, 1.57 |
| Time, one thread | 0.5 s | 0.5 s |

Polishing under 55 over 4 rings gives 47.2 and 40.1, but steps up to 1.77.

**The outline has to be fine enough for the sharpest edge.** At 5,001 even points it
turned 36 deg between two of them at the radial turbine's leading edge, whose
radius is under 0.1% of chord, and the grid followed. With as many even points as
keep that under 3 deg, 43,000 to 88,000 on the radial rows, no refined cell turns
more than 13 deg on the 8 cases, where 34 was the worst. The mesher as it is has the
fault too.

Fewer points do as well: the section's own 4,300, clustered round its edges, never
turn more than 2.2 deg from one to the next, so stretches of them are halved only
until each turns under 3 deg and is under a thousandth of the way round. That is
about 1,500 on any blade. The spacing wanted has still to come from all of them,
as its curvature is smoothed from point to point.

### Across the O block

The lines across the O block are as long as the smoothing leaves them, from 3 to 15
times as long at one place as another on the same section, so one count of cells
cannot give them all the wall cell, the growth and the cell at their end. What is done
about it now is under "The wall cell" below; this is how it was first.

- **A third pull, on their lengths** (`--thick`): each is stretched a share of the
  way towards the length that steady growth from the wall cell to the next cell out
  would fill. A tenth, for growth of 1.2. More, or for growth of 1.15, folds the
  radial rows, which have 4 or 5 coarse cells across the O block. Fading it out near
  the corners leaves the lines that most need it.
- **Cells that only ever grow outwards.** A line too long grows from the wall cell as
  fast as it must to the size of the next cell out and then keeps it. One too short
  starts from a thinner cell, down to half that wanted, and below that its last
  cell is the one that gives. As few cells, a multiple of four and at least 12, as
  keep 95% of lines growing at under 1.3.

Meeting the outer cell exactly with no floor on the wall cell left slivers at a
twentieth of the size wanted, and corners of 13 deg.

### The wall cell, to within a fifth

The lines were sized for four cells fewer than they were given, 12 or 16, as thicker O
blocks crowd the corners outside them. So the first cell was 0.50 to 0.55 of that asked
for on most of the blade, and at y+ 1, 16 cells grew by 47% each. Wall cell, growth and
skew trade against each other, through the count: for the same wall cell and cell
outside, fewer cells grow faster and make a thinner block.

- **Sized for its own count, from 0.8 of the wall cell**, and each line then starting from
  0.8 to 1.2 of it, whichever fills it at one rate. Sized from the whole wall cell, corners
  are 1 to 3 deg worse and the hub of `comp_022_stage` kinks by 26 deg.
- **The count by trial** on the middle section, swept 100 times for each: the fewest, from
  8 to 48, with 80% of lines growing by under 1.3. Asking it of 95% gives turbine stators
  12 cells growing at 1.17 and not 8, and corners of 30 to 33 deg and not 42 to 44, for the
  sake of a few lines by the corners.
- **Long lines** grew as fast as they must to the size of the next cell out and kept it: by
  3.5 times in one step, with 8 cells. Past 1.3 they now go over that size by as many times
  as their growth is over 1.3. Steps over 2.5 went from 10 of 89 rows to 1.

At y+ 1, 24 cells growing by 26 to 30%.

### All 64 rows

192 sections, from nothing to refined, in 30 s on 16 cores:

| | |
|---|---|
| Settled | all |
| Coarse worst corner, median, lowest, before the polish [deg] | 52.6, 32.5 |
| Refined worst corner, median, lowest [deg] | 47.6, 38.1 |
| Refined cells under 30 deg | none |
| Step along the blade, median, worst | 1.23, 1.37 |
| Step anywhere but across the O block, median, worst | 1.35, 1.76 |
| Growth across the O block, 95% of lines, median, worst section | 1.21, 1.30 |
| the same, fastest of any line | 1.36 |
| Next cell out over the last, worst line, median, worst section | 1.5, 3.2 |
| Wall cell over that wanted, least, typical | 0.44, 0.65 |
| Most the blade turns in a cell [deg] | 19 |
| Time a section, one thread, median, longest [s] | 0.8, 2.0 |

Every block is a multiple of four cells each way. The command:

    uv run python bench/ohp_coarse.py turb_008_rotor --extras corner orth \
        --spacing 3 --spacing-mid 1 --counts max --corners mean \
        --even 0.3 0.3 4 --mesh cor_fac=0.7 --mesh cor_fac_mid=0.7 \
        --half --polish --mesh polish_below=45.0 --refine --thick 0.1 1.2

## The bench cases

Same setup, every row, lowest of 2, 50 and 98% span [deg]. Today's is the mesher's
nearest swept plane before its polish.

| Row | Today, swept | New, swept | New, polished |
|---|---|---|---|
| Axial turbine stator | 26.7 | 38.6 | 38.6 |
| Axial turbine rotor (0.2 with its tip gap) | 28.9 | 40.5 | 40.5 |
| Turbine cascade | 27.6 | 44.0 | 44.0 |
| Compressor cascade | 20.3 | 43.5 | 43.5 |
| Radial compressor | 14.9 | 30.8 | 37.8 |
| Radial turbine | 11.8 | 32.0 | 32.2 |
| `sweep3_0001` stator | 19.6 | 31.2 | 35.6 |
| `sweep3_0001` rotor | 21.0 | 22.9 | 33.5 |
| `sweep3_0004` stator | 22.3 | 32.3 | 32.3 |
| `sweep3_0004` rotor | 22.9 | 24.3 | 32.4 |

The new figures leave the tip gap out, and are from before the corners were
evened.

## Up the span

`bench/ohp_stack.py CASE --stack`: 17 sections smoothed, cubic splines through them
(the blade's nodes by arc length, then put on the blade), every plane of the mesher's
own span grid refined, and the row compared in 3D with the mesher's own.

- From 9 sections, the 8 between are as good as smoothed on 7 of 8 rows. By the hub of
  `comp_015_rotor`, with 91 deg of twist, they are not, so 17.
- One count across the O block for a whole row costs nothing. It is the fewest of 12
  and 16 with 95% of lines growing by 1.3 or less at mid-span; the same rule on all 17
  sections gives the same count on the 8 rows.
- Each section comes to rest a little apart from the next, by a quarter of a cell or
  so, and the lines up the span kink: by 60 deg in the radial compressor. Settling 50
  times tighter leaves it. A third of it is the ring of blade nodes turning as one.
- **The cure is to sweep the sections together.** All start from scratch; over and
  over, each is swept 50 times and then put 30% of the way to the mean of those either
  side, with one Anderson mixing for all, until none moves. What changes steadily up the
  span, such as twist, is left alone. 50% flattens blades that change fast by the hub:
  `comp_015_rotor` goes to 27 deg and the rotor of `comp_022_stage` to 8; at 10% the
  lines up the span of `turb_008_rotor` kink twice as much; 20% is much as 30%.
- Before, they were settled one at a time, each from the one before, out from mid-span,
  and linked for 100 sweeps at the end. By the hub of `comp_022_stage` each section
  then settled worse than the last, to a fold, where from scratch they do not. The new
  way is 2 deg lower on the median rotor.
- The lines across the O block go to the length that suits 4 cells fewer than it is
  refined to, the same on every section. When each section chose its own count, the
  lines jumped between sections (an 11 deg kink in `comp_002_rotor`, now under 1);
  for as many cells as refined, they crowd the corners (6 deg in the radial turbine).

All 64 rows of the sweep and the two radials, no tip gap, no cell folded in either
mesh [deg]:

| | Today | New |
|---|---|---|
| Worst corner, median row | 32.8 | 44.8 |
| Worst corner, lowest row | 24.4 | 33.6 |
| Rows under 30, under 35 | 5, 47 | 0, 2 |
| Sharpest kink, median row | 5.1 | 1.5 |
| Sharpest kink, worst row | 109 | 12 |
| Cells, all rows | 38.2M | 34.9M |

The lowest are `comp_009_rotor` (33.6, today 31.3), `comp_015_rotor` (33.9, 27.9) and
the radial turbine (36.4, 30.6). Six compressor stators are 1 to 5 deg lower than
today, none under 36, and four of them kink by 2 to 6 deg where today's hardly do.
Growth along the lines across the O block is at most 1.37, steps along the blade at
most 1.48, on a radial; the wall cell is at least 0.40 of that wanted.

Smoothing a row takes 3 to 6 s on 2 threads or more, but 23 s for `turb_007_rotor`: 22 of
them are the mesher's layout, whose search for a cell count (`_unit_free`) takes a
thousand steps on each section. `ember.elliptic.settle_sweeps` stretches
the lines across the O block itself, and lets go of Python's lock, so that sections are
swept side by side: 9 times as fast as before.

Tried on the kinks, and worse: holding each section's ring where the last one's was
(fights the twist, folds); evening the spacing wanted up the span (no gain); starting
each again from the mean of its neighbours, once; filtering the finished sections, or
fitting them with fewer coefficients (blurs the twist by the hub of `comp_015_rotor`,
which folds); linking the blade's nodes alone, or less; linking with no settling first;
33 sections (kinks more).

### One line spaced unlike its neighbours

The hub of `turb_012_stator` came out at 29 or 39 deg refined, from coarse grids both
at 43. Where the cell beyond the O block is smaller than the wall cell wanted, the
rules for the cells along a line did not meet: a line just too long to fill with
cells no longer than the last had them all scaled up, while the next started from
half the wall cell and grew. Its nodes were out of step with its neighbours', by up
to 0.16 of the line, and the cells between were skewed. Now a line too long keeps its
first cell and grows past the last, which meets the other rule, and the cells, as
fractions of each line, are evened over neighbouring lines as a Gaussian one line
wide. Without the evening `turb_001_stator` loses 6 deg.

## The inlet and outlet

`bench/ohp_ends.py` extrudes them from the cut, every plane of a row at once, in
multiples of 4 cells. As the mesher does, but for:

- **Lines up the span brought radial.** Each plane is slid round as a whole, so that
  all come to the end of the duct at the same angle round the machine. The lines along
  it leave at the angle of the grid at the cut, go at a steady slope, and are
  meridional again at the end. No plane is turned more than 20 deg for it; where that
  is not enough, all are undone by the same share. The lines reach the cut nearly
  meridional already, so there is little of their own angle to lose.
- **Simpler spacing.** One spacing for every line, scaled to start from the last cell
  inside the cut, evened over 16 lines across the pitch and 2 planes, the scaling
  fading to the end. Nothing else of the mesher's search for what can be matched.

66 rows, no tip gap in today's, no cell folded, both end blocks of each:

| | Today | New, not slid | New |
|---|---|---|---|
| Worst corner, median and lowest [deg] | 77, 48 | 77, 61 | 73, 54 |
| Lines up the span from meridional, mean, median row [deg] | 8.1 | 6.3 | 3.9 |
| The same at the end of the duct | 8.1 | 6.3 | 0.0 |
| Cell step at the cut, 95%, median and highest | 1.20, 1.56 | 1.11, 1.20 | 1.11, 1.20 |

The twist at the cut is 0.24 chords hub to casing on the median row, 1.21 at most. It
is all undone on 63 rows; by 82 and 78% on `comp_015_stator` and `turb_005_stator`,
and 28% at the inlet of the radial compressor, 0.27 chords long for 0.52 of twist. A cap of 30
deg leaves only the last, for 3 deg off the lowest corner; 10 deg undoes 48 rows.

On the stators, which have the same planes in both, these blocks have 9% more cells
than today's and the whole row 3% fewer. Evened over 2 lines, not 16, the step at the
cut goes but neighbouring lines are sheared, by up to 16 deg.

Blocks that end at a mixing plane are not done: every row here has a duct either end.

## The tip gap

`--tip` on `bench/ohp_stack.py`. Nothing in the main grid is changed to suit the gap.
Its two blocks are laid out as the mesher's, node for node with each other along the
lower side and both ends, but built by `bench/ohp_tip.py` in one go: the outline
offset inwards, cut off by a straight line at nose and tail, and straight lines across
between nodes level along the camber. Eight numbers and which nodes the H block's
corners are at say it all, and the best are found by trial (Nelder-Mead, some 1,000
grids) on the plane at the top of the blade, then used on every plane to the casing.
What is made least is the worst corner over both blocks at once, smoothed, and the
steps in size along them. Lowest corner [deg], in 3D at the row's own clearance, no
cell folded:

| Row | Main, today | Main, new | Gap, today | Gap, new |
|---|---|---|---|---|
| `turb_005_rotor` | 26 | 43 | 30 | 54 |
| `turb_008_rotor` | 20 | 47 | 32 | 53 |
| `turb_012_rotor` | 24 | 43 | 37 | 51 |
| `comp_002_rotor` | 32 | 48 | 38 | 51 |
| `comp_009_rotor` | 31 | 34 | 39 | 48 |
| `comp_015_rotor` | 24 | 34 | 45 | 45 |
| Radial compressor | 31 | 45 | 36 | 52 |
| Radial turbine | 29 | 36 | 44 | 49 |

- The mesher's own gap blocks on the new grid: 20 to 33.
- Three cells meet at each corner of the H block, so none can do better than 60 deg
  there, at 120 each.
- Cells along the O block step by at most 2.1, where the mesher's step by 3 to 3.8.
- The H block is 12 cells across, or 16, the fewest allowed being 12; the mesher's is
  20 to 32. Not known to be enough for the leakage.
- The wall cell is down to 0.1 of that wanted round the edges, where the gap's O block
  is too thin for 8, as in the mesher's.
- The search takes 0.4 to 2 s a row: `bench/ohp_tip.f90`, which the bench compiles
  itself, builds and scores a grid in 0.1 to 0.7 ms, to round-off of the Python.
- The blocks are built about the cut through the O block, which has to be at the
  trailing edge. The blade's nodes slide, by up to 26 cells, so the cut is moved to the
  node nearest it, in steps of 4.
- The lines up the span of the main grid kink by 1 to 12 deg, today's by 22 to 129.

In the mesher, the H block is also a multiple of 4 cells long, so multigrid can halve it
twice like every other block. If the gap matches all round, that only takes a multiple
of 8 cells round the blade, wherever the corners are: rows short of it get 4 more round
the nose. If not, the search keeps to corners that give it, which costs up to 4 deg on
the 63 random rows and stages and `turb_007_rotor`, where the length was odd before.

Tried: adding up the worst corners of the two blocks, which makes the H block better
than it need be at the O block's cost; bowing the H block's ends, which the search
made almost straight.

## A tip gap that matches all round

For solvers with no interpolated interface. An H block meets the O block node for
node all round only with as many cells on one side of the blade as the other. The
blade's nodes come 10 to 26 short of that at the leading edge, whatever spacing is
asked for along the sides: the passage block, with as many cells on both its sides,
holds them. A plain H block forced to match is 4 to 30 deg at worst.

### Blade nodes brought level towards the casing

`--match` on `bench/ohp_stack.py`, `always`, `never` or by default `auto`, which is
matched unless that leaves a corner under 30 deg on the smoothed sections, and then
smoothed again with no matching. Two blocks again, searched for as without it but
only among corners with as many cells between them on either side. The blade's nodes
are paired, `i` with `K - i`, and where a line joining a pair leans over 15 deg both are
pulled level along the camber line, in the same balance that spaces them and squares
the grid to the blade: a third pull in ember's `settle_sweeps`, its `pairs`. The limit
goes to 90 deg, so no pull, at the hub. Nothing is frozen, and a pair slides along
the blade as one. It is there from the start but for the first 300 sweeps. A matched row has 4 coarse cells more round the
nose, 8 once refined: the passage block has as many cells on both its sides, so level
nodes run its lines straight across the pitch, where the channel slopes, and those
let them lean. Lowest corner [deg], all nodes matched, no cell
folded, from before the wall cell was put right and with the pull from half span up;
today's with `tip_match` 1:

| Row | Main, today | Main, new | Gap, today | Gap, new |
|---|---|---|---|---|
| `turb_005_rotor` | 26 | 39 | 30 | 47 |
| `turb_008_rotor` | 20 | 39 | 32 | 50 |
| `turb_012_rotor` | 24 | 42 | 37 | 49 |
| `comp_002_rotor` | 32 | 45 | 38 | 47 |
| `comp_009_rotor` | 31 | 38 | 39 | 45 |
| `comp_015_rotor` | 23 | 34 | 45 | 45 |
| Radial compressor | 31 | 43 | 36 | 46 |
| Radial turbine | 29 | 37 | 44 | 46 |

- The lines up the span kink by 2 to 18 deg, today's by 22 to 98.
- Pulled from the hub up and not from half span, the same shift is spread further: the
  median rotor kinks by 3.2 deg and not 4.4, `turb_022_stage` goes from 29 to 33 deg and
  the radial compressor from 36 to 41. One of 45 loses, `turb_026_stage`, 42 to 31.
- Settles in 700 to 900 more sweeps on most sections, 2 to 3 s a row.
- The weight, 3 against 1 for squareness, matters little from 1 to 10, but at 10 a
  section of `turb_012_rotor` stalls and is 20 deg. At 1 the gap is 1 to 11 deg worse
  on most rows.
- Which pairing matters little: two nodes either way is 5 deg at most in the main
  grid, with nothing folded. The one whose worst pair is nearest level is taken.
- Before, nodes were nudged level between sweeps, outside the kernel: 120 rounds that
  could not tell when they had settled, folding `comp_015_rotor` at 30, with the main
  grid 1 to 6 deg worse on every row.

### All 64 Sobol rows

Lowest corner on each row [deg], as median and lowest over the 16 rows. No cell folded.

| | Main, today | Main, new | Main, matched | Gap, today | Gap, new | Gap, matched |
|---|---|---|---|---|---|---|
| Compressor rotors | 31, 23 | 46, 34 | 42, 34 | 39, 36 | 51, 44 | 47, 41 |
| Turbine rotors | 30, 20 | 46, 42 | 38, 23 | 34, 23 | 53, 51 | 48, 45 |
| Compressor stators | 37, 29 | 40, 37 | | | | |
| Turbine stators | 31, 24 | 46, 39 | | | | |

- Today's leaves the gap of five turbine rotors unmatched, by `tip_match` 0.
- With no matching the main grid is better than today's on 58 rows, with no corner under
  30 deg. The other six are compressor stators, 2 to 5 deg worse, none under 36.
- `--match auto` matches 31 of the 32 rotors, the lowest corner 34 deg. The other is
  `turb_007_rotor`, 8 cells across the passage: 23 deg matched, and 25 by today's, but
  42 not matched. The smoothed sections of it are 24 deg at worst, and 36 or more on
  every other, so the choice between is clear.
- With no cells more round the nose `turb_007_rotor` was 3 deg and `turb_014_rotor` 28,
  now 34. Cells round the tail or along the sides: better on some rows, worse on others.
- Lines let lean 20 deg and not 15 gain under 1 deg in the main grid for 5 in the gap;
  25 to 30 take the gap to 30. Pulling less by the nose or tail takes it to 10 to 29.

### Rows and stages at random

`bench/ohp_rows.py`: half of the designs a stage, half one of its rows, with ducts and
gaps of 0.4 to 1.6 chords. The inlet and outlet blocks do as they are for the blocks to a
mixing plane, whose nodes meet those of the next row's to round-off. Of the first 63
cases, 89 rows, today's has 19 of its 88 under 30 deg. Results now are at the top.

## Next

- A solve in ember through the tip gap: whether 12 cells across its H block are enough,
  and where it does not match, how the interpolated interface does. No flow has been
  solved on these meshes yet.

## Tried, and not worth repeating

- Matching the tip gap by U-turns inside it, which take back out the cells one side of
  the blade has over the other: five blocks, 17 to 24 deg on `turb_008_rotor`. The
  surplus builds up all along the blade, not at its ends, so lines across the middle
  lean. To keep them within 45 deg takes two pairs of U-turns, eight blocks, on five
  of the eight rows, and up to 19 on the radial turbine.
- The H block's corners on multiples of 4, for `resolution_factor` to scale the stretches
  between them evenly: steps of 4 to 6 at 1.25 and 0.5 go, but the gap's worst corner
  falls from 44 to 12 deg on the radial turbine and 45 to 31 on `comp_001_stage`. Use 2.
- More of the wall cell's tolerance for `turb_022_stage`: 29 to 34 deg whatever the count
  and thickness of the O block. Matching its tip gap is what holds it; 44 with none.
- `tip_match_from` at any one value, or from the node shift over the span
  available: the estimate barely predicts the lean (correlation 0.23), and even
  the best value for each rotor gains 0.8 deg on average.
- More coarse cells on the passage sides of a matched row: helps
  `comp_015_rotor` only. Following the unmatched counts leaves six turbine
  rotors unable to mesh.
- Corners from mid-span, or following the rule up the span, with today's
  smoothing: as many rows worse as better.
- A stronger polish: all rows pass and fewer are under 30, but it hides the grid
  underneath.
- Trial sweep at the casing to choose the tip layout: best of the heuristics, 5
  rotors switched and poor cells from 37,377 to 787, but the threshold was fitted
  to the same rotors.

## Cautions

- Isolated sections do not have to stack, so these are best cases.
- All settings were judged on the same 64 rows. Try a new sweep seed before
  trusting small differences.
- In the tables up to rung 4, a few sections in each did not settle within 20,000
  sweeps, before the mixing was mended; their figures are where they stopped.
