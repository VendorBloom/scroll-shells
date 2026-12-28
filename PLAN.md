# The test on Paris 4, written down before it was run

28 December 2026. The method was made on PHerc0332 (24,452 winding anchors set by hand by the project), PHerc0139 (published surfaces named w023 to w059) and made-up scrolls. Paris 4 has been read (`sample`), nothing of it measured or looked at.

What will be done, once, with the code of this commit: `python -m scrollshells measure PHercParis4 --every 2`

- **Count:** the winding on which most of the outside lies (`report.scroll_count`, numbers from the sheets). Pass: 130 plus or minus 3, the number the project uses for its shell.
- **Shell:** radius of our shell against the published `outer_shell` on the cells that both have. Pass: median difference below 15 voxels, one winding.
- Also written down whatever comes out: the same count by weight and by density, our number at the published shell, and the differences from the 48 and more winding numbers set by hand in `abs_winding.json`.

On the two scrolls used to make the method the same code counts 65 where the project uses 62 (PHerc0332), and is 1.2 windings too high at the surfaces w023 to w059 (PHerc0139, median).

## What came out (run 11, commit 13a1802)

Both parts failed as written. The count is 149 (not 130 plus or minus 3); our shell and the published one are 52 voxels apart (median, not below 15). The way the sheet winds came out right. Looking for the reason we found that the published shell of Paris 4 does not touch the papyrus in the pictures of the CT. So the published shell cannot serve as the judge, and the winding counts are not offered as a result.

# The second test: the CT as judge, written down before it was run

28 December 2026, 14:35 UTC. It is about the shells only, as they came out of run 11, with nothing changed. A first form of this check had been started at 14:20, before this rule was written; it was cancelled before it showed a number.

**Where.** 3,000 places spread evenly over the area of each of our shells, as the files hold it (`scrollshells build`, seed 2). At each place the CT is read along a straight line outwards from the centre line, within the slice, one value per voxel, from 160 voxels inside to 400 outside.

**What is papyrus.** Brighter than halfway between air (the commonest value in the last 30 voxels before the edge of the mask) and papyrus (the middle value of the bright class 10 to 60 voxels inside our shell).

**Measured at every place**
1. share of papyrus in the 15 voxels (one winding) just inside the shell,
2. share of papyrus in the 15 voxels just outside it,
3. distance from the shell to the outermost papyrus on the line: the outer end of the outermost stretch of more than 5 voxels of papyrus in a row (a sheet is about 10 thick; dust and the thin traces on the case are not sheets). Positive: papyrus lies outside the shell. Negative: the shell floats outside the papyrus.

**Judged side by side, on the same lines**
- our shell,
- the published shell, where there is one: Paris 4 and PHerc0332 (also over the whole of its own area),
- on every scroll the edge of the mask less 4 voxels, the recipe the file of the published PHerc0332 shell names.

A shell is better at a place if it is closer to the outermost papyrus by more than 2 voxels.

**Pass mark for a scroll, in each volume it is made for:** middle distance at most 10 voxels, and at least 80 percent of the places within 15 voxels. A scroll that fails gets no shell here, only its numbers.

**Pass mark for the whole:** Paris 4 and PHerc0332 both pass, on each of them ours is better than the published shell at more than half of the places, and at least 12 of the 18 scrolls pass. If not, no shells are published.

All numbers will be shown for all scrolls, with their spread and the share of places where the other shell is better.
