# Does the rest of the display help predict target disappearance?

[Hasegawa and Kondo (2024), experiment 1](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2024.1472278/full)
lets us vary the surrounding contours while holding the two competing bars fixed.
One eye sees a horizontal target and the other a vertical bar. In five conditions
the target eye also sees a vertical bar at one of five offsets from the other eye's
vertical bar. In a sixth condition that extra bar is absent. Both eyes see a frame
and a fixation mark.

The observers held a key while the horizontal bar was invisible. The outcome here
is the total number of seconds the key was down during a 30-second trial. The
study did not record the first loss of a single percept or a judgment of shape.
The [proposed fusion study](fusion_transfer.md) needs those reports on multiple
families of shapes from the same people.

## What changed in the public trials?

Each of nine observers completed six trials per condition, for 324 trials.
I averaged the six repeats for each person before computing group means.

| Extra vertical bar | Mean seconds hidden | Observers below their own no-extra mean |
|---|---:|---:|
| Absent | 9.57 | — |
| Aligned | 3.86 | 9/9 |
| 10.8 arcmin | 4.63 | 9/9 |
| 21.6 arcmin | 5.70 | 9/9 |
| 32.4 arcmin | 6.43 | 9/9 |
| 43.2 arcmin | 6.66 | 8/9 |

An arcminute is one sixtieth of a degree of visual angle. The added bar reduced
mean target disappearance by 5.71 seconds when aligned. A calculation limited
to the two competing contours gives the same score in every row.
[Condition means and model scores](../../outputs/binocular_rivalry/public_context/conditions.csv)

## What transferred?

**Holding out a displacement.** For each observer, I fitted a straight line
with an intercept from one predictor to seconds hidden at four of the five
offsets. I predicted the omitted offset, repeated this for each offset, and
averaged the absolute errors across 45 observer-by-offset means. A constant
predictor gives that observer's training mean. Predictions are bounded to
the trial duration. All 54 trials without an extra bar were excluded here.

| Predictor | Mean absolute error in seconds |
|---|---:|
| Fixed competing bars only | 1.595 |
| All bars in both eyes | 1.467 |
| All bars, frame and fixation mark | 1.061 |
| Physical horizontal offset alone | 0.969 |

[Errors by held-out offset](../../outputs/binocular_rivalry/public_context/held_out_offsets.csv)

**Holding out the removal of a contour.** Fitting on all five offsets and
testing without the extra bar gave the following predictions. Absence has no
defined offset. Zero offset means two vertical bars are aligned.

| Predictor | Mean forecast without the extra bar | Actual mean | Mean absolute error over all six conditions, each held out in turn |
|---|---:|---:|---:|
| Fixed competing bars only | 5.46 s | 9.57 s | 2.04 s |
| All bars | 5.93 s | 9.57 s | 1.93 s |
| Whole display | 4.21 s | 9.57 s | 2.43 s |

[Errors when the extra bar is absent and across all six conditions](../../outputs/binocular_rivalry/public_context/held_out_conditions.csv)

The whole-display model underestimated disappearance for all nine observers
when the extra bar was absent. It scored that display as more similar across
eyes than four of the five displays with the bar. The observers' average
disappearance time was longest without the bar. The shared frame dominates
the direction of both vectors, and normalization changes the score when a
component is added. The frame was constant across trials, so these comparisons
cannot tell us whether observers used the frame. This is an exploratory
comparison on five offsets and one removal, with repeated measures on nine people.

## How each eye is represented

The [script](public_context.py) separates the red target, black vertical
components and blue reference marks using the stimulus colors. Color labels
select contours but never enter the similarity score. I traced each visible
boundary clockwise from its topmost, then leftmost pixel, including both
boundaries of the thin frame. Where red interrupts black the two visible black
components stay separate. The no-extra-bar input uses the unchanged target
and references from the aligned panel, omitting the black component in the
target eye. The archive lacks a separate target-only panel.

Each curve gets the existing [six-input random Fourier feature encoder](retinal_position.md).
Its inputs are the two tangent components, signed curvature, fractional
distance along that curve, and two image coordinates relative to the common
panel center. I used the existing four-pixel position width directly on
the PNG grid. That is a modeling choice without a fitted retinal calibration.

For each of eight fixed sets of 512 features, integrate along each contour,
normalize the result to unit length, multiply by its pixel perimeter and sum
within an eye. Compare the eye sums by one minus the cosine of their angle.
Average this discrepancy over projections and the two mirrored display
versions. The analysis pairs the CSVs by their matching filenames. One
filename has different test_eye flags between folders, so it makes no
eye-specific inference.

The full sum keeps the spatial arrangement. A single comparison of the sums
mixes every left contour with every right contour. The code retains separate
components for the three comparisons above. A further hypothesis is to group
contours within each eye and ask which other contours support a match for the
target. An informative control would preserve the target and local offsets,
then rearrange the surrounding segments in both eyes so they either form a
closed outline with the target or stay disorganized. This dataset does not
isolate that effect or establish that the model discovers groups.

## Reproduction

The local copy is `data/hasegawa.zip`. If it is missing, save the
[authors' public data and stimuli](https://codeload.github.com/senri0304/gradual_change_s2r/zip/0bc6fad6e2237c7fb03467f42a0d5c4bb9b28cae)
there without extracting the ZIP. Run from the project root with the project
Python environment active.

```powershell
python -m computationalExperiments.binocular_rivalry.public_context data/hasegawa.zip
python -m unittest tests.test_public_context tests.test_retinal_position tests.test_fusion_transfer
```

The script reads only the experiment 1 CSVs and PNGs and writes aggregate
results. The authors' [repository](https://github.com/senri0304/gradual_change_s2r/tree/0bc6fad6e2237c7fb03467f42a0d5c4bb9b28cae)
also contains experiment 2, with different observers and dots instead of
the extra bar. Those records cannot test transfer within the same observer.

## Other public leads

- [Grove, Finlayson and Ono (2014)](https://pubmed.ncbi.nlm.nih.gov/24919351/)
  report fusion limits and distinguish seeing double from rivalry. Their
  [individual plots in experiment 2](https://www.academia.edu/54164589/The_effect_of_stimulus_size_on_stereoscopic_fusion_limits_and_response_criteria)
  vary bar width within a family. I could verify the plots only.
- [Pedziwiatr et al. (2026)](https://link.springer.com/article/10.3758/s13414-026-03265-0)
  study grouping of features across eyes during rivalry. Their
  [public archive](https://zenodo.org/records/18924437) includes button reports,
  eye measurements and analysis code. It addresses grouping during rivalry.
