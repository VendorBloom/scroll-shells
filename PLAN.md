# The test on Paris 4, written down before it was run

28 December 2026. The method was made on PHerc0332 (24,452 winding anchors set by hand by the project), PHerc0139 (published surfaces named w023 to w059) and made-up scrolls. Paris 4 has been read (`sample`), nothing of it measured or looked at.

What will be done, once, with the code of this commit: `python -m scrollshells measure PHercParis4 --every 2`

- **Count:** the winding on which most of the outside lies (`report.scroll_count`, numbers from the sheets). Pass: 130 plus or minus 3, the number the project uses for its shell.
- **Shell:** radius of our shell against the published `outer_shell` on the cells that both have. Pass: median difference below 15 voxels, one winding.
- Also written down whatever comes out: the same count by weight and by density, our number at the published shell, and the differences from the 48 and more winding numbers set by hand in `abs_winding.json`.

On the two scrolls used to make the method the same code counts 65 where the project uses 62 (PHerc0332), and is 1.2 windings too high at the surfaces w023 to w059 (PHerc0139, median).
