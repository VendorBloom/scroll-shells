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

28 December 2026, public at 14:32 UTC, before the run. It is about the shells only, as they came out of run 11, with nothing changed. A first form of this check had been started at 14:20, before this rule was written; it was cancelled before it showed a number.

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

## What came out (run 14, commit e290b87)

**The whole fails.** Paris 4 and PHerc0332 both miss the mark of 80 percent within one winding (71 and 68 percent), so by the rule no shells are published. 14 scrolls were judged; the other four were not run any more.

Distances are in voxels, positive where papyrus lies outside the shell, negative where the shell floats outside the papyrus. "Within" is the share of places at most 15 voxels, one winding, from the outermost papyrus. "Better" is the share of places where the other shell is closer than ours. Volumes that begin with 20261223 are the new ones of 23 December; there our shell was carried over with [scroll-frame-maps](https://github.com/VendorBloom/scroll-frame-maps).

|Scroll|Volume|Area covered|Ours: middle distance|Ours: 10 / 50 / 90 %|Ours: within|Edge of the mask: within|Published shell: middle distance; within|Lines without papyrus, of 3,000|Verdict|
|---|---|---|---|---|---|---|---|---|---|
|PHerc0125|20250821151825|56%|5.5|+2 / +6 / +18|85%|30%, better at 17%|none published|9|pass|
|PHerc0125|20261223220532|56%|7.5|+2 / +6 / +108|59%|38%, better at 37%|none published|182|**fail**|
|PHerc0139|20260102150214|42%|9.5|-26 / +6 / +20|66%|28%, better at 16%|none published|7|**fail**|
|PHerc0139|20261223220525|42%|28.5|-30 / +14 / +76|35%|21%, better at 36%|none published|34|**fail**|
|PHerc0191|20250821151635|52%|4.5|+2 / +4 / +10|93%|12%, better at 3%|none published|7|pass|
|PHerc0191|20261223220531|52%|5.5|-32 / +4 / +8|84%|14%, better at 12%|none published|155|pass|
|PHerc0211|20250821151803|57%|5.5|+2 / +6 / +12|91%|20%, better at 6%|none published|6|pass|
|PHerc0211|20261223201402|57%|6.5|-102 / +4 / +12|69%|20%, better at 25%|none published|328|**fail**|
|PHerc0257|20250821151750|46%|5.5|+2 / +4 / +12|92%|20%, better at 5%|none published|17|pass|
|PHerc0257|20261223202814|46%|6.5|-108 / +4 / +10|71%|18%, better at 23%|none published|404|**fail**|
|PHerc0268|20251110183117|25%|4.5|+2 / +4 / +8|94%|25%, better at 6%|none published|7|pass|
|PHerc0268|20261223214137|25%|5.5|-102 / +4 / +8|69%|26%, better at 31%|none published|139|**fail**|
|PHerc0332|20251211183505|60%|8.5|-34 / +2 / +14|68%|20%, better at 14%|35.9; 20%, better at 14%|12|**fail**|
|PHerc0358|20250821151737|51%|4.5|+2 / +4 / +10|93%|16%, better at 5%|none published|6|pass|
|PHerc0358|20261223203033|51%|5.5|-86 / +4 / +10|76%|19%, better at 18%|none published|250|**fail**|
|PHerc0813|20250821151723|46%|5.5|+0 / +4 / +10|91%|19%, better at 6%|none published|14|pass|
|PHerc0813|20261223203449|46%|7.5|-106 / +2 / +8|60%|29%, better at 37%|none published|193|**fail**|
|PHerc0826|20250821151701|52%|6.5|+0 / +6 / +14|88%|14%, better at 6%|none published|10|pass|
|PHerc1203|20250820131727|52%|4.5|+2 / +4 / +14|89%|16%, better at 4%|none published|14|pass|
|PHerc1203|20261223201356|52%|5.5|-14 / +4 / +12|81%|18%, better at 12%|none published|129|pass|
|PHerc1218|20250521120456|44%|5.5|-0 / +4 / +12|90%|21%, better at 9%|none published|1|pass|
|PHerc1218|20261223210333|44%|5.5|-8 / +4 / +12|85%|22%, better at 12%|none published|0|pass|
|PHerc1451|20260319101107|49%|7.5|-28 / +4 / +16|71%|23%, better at 13%|none published|14|**fail**|
|PHercParis4|20260411134726|51%|7.5|-22 / +2 / +18|71%|0%, better at 0%|50.0; 7%, better at 4%|4|**fail**|

What can be read from it, and no more:
- In the ten older volumes at 9.36 and 8.64 micrometres our shells reach the mark (85 to 94 percent within one winding). In all four volumes scanned at 2.4 micrometres and read at 9.6 they miss it (66 to 71 percent).
- In seven of the ten new volumes they miss it as well. There, up to 14 percent of the lines meet no papyrus at all. We have not found out why.
- The published shell of PHerc0332 is, as its own file says, the edge of the mask. The published shell of Paris 4 runs outside the papyrus, by 50 voxels in the middle. We say this without blame and thank the team for the data.
