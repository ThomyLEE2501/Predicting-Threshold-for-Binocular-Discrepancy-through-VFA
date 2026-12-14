# Can an observer's fusion threshold predict a new shape?

**Hypothesis.** A person loses a stable, single percept when the discrepancy
between the two eye images first reaches a person-specific value. Fit that
value using training shapes and predict the physical offset for new shapes.
This tests transfer to new stimuli for the same person. No human data have
been collected for this pilot.

## The comparison that distinguishes the models

Suppose an observer first loses the square at a maximum vertical offset of
6 model pixels. These are interpolated forecasts under that assumption.

| Discrepancy held constant across shapes | Circle | Octagon | Cross |
|---|---:|---:|---:|
| Maximum offset | 6.00 | 6.00 | 6.00 |
| Root mean square offset | 4.90 | 4.63 | 5.27 |
| Six-input random Fourier features (RFF) | 4.78 | 4.23 | 4.30 |
| Direct Gaussian calculation | 4.74 | 4.19 | 4.34 |

The root mean square is the square root of the average squared vertical
offset, weighted by length along the original outline. It predicts the
circle breaks before the cross. The RFF model predicts the cross breaks
first. Seven of eight individual random draws give that ordering at this
assumed square threshold. The direct calculation checks whether the effect
also occurs without the random approximation.

[Computed discrepancies](../../outputs/binocular_rivalry/fusion_transfer/discrepancies.csv)
and [conditional predictions](../../outputs/binocular_rivalry/fusion_transfer/conditional_example.csv)
come from [fusion_transfer.py](fusion_transfer.py).

## Model and inputs

All five outlines span 120 by 120 model pixels. Both eyes trace clockwise
from the top center. For each point $(x,y)$ relative to the center, define
$w=xy/\max |xy|$, where the maximum is over the original contour. Present
the two points $(x,y+aw/2)$ and $(x,y-aw/2)$. Their mean is the original
point and their maximum vertical separation over the contour is $a$.
For a square, $a=6$ makes the vertical sides 114 and 126 units tall in
one image and reverses them in the other. This is a controlled planar
distortion. It does not simulate a calibrated viewing distance.

The [six-input encoder](retinal_position.md) uses two heading components,
signed curvature, the parameter along the arc, and two image coordinates.
We fixed the position width at 4 model pixels for this pilot. For each of
eight random projections we integrate 512 cosine features over the outline
and divide the resulting vector by its length. The RFF discrepancy is one
minus the average left/right dot product over those eight projections.
The direct Gaussian comparison uses the same inputs and normalization.
Widths, weights, contour origins and projections stay fixed across shapes.

For each discrepancy measure and shape, the code checks that scores increase
over 25 levels from 0 to 12 in steps of 0.5. The inverse calculation uses
linear interpolation between adjacent measurements. The extra decimals in
the forecasts describe that calculation, not behavioral precision.

## Proposed measurement

1. Use separate views for the two eyes, a shared fixation reference and a
   fixed angular size, contrast, stroke width, exposure and rate of increase.
   Record the mapping from model pixels to visual angle and account for the
   display's geometry. Preserve the same scale across test shapes.
2. Begin each run with a stable single outline. Increase the offset using
   the same 25 levels. Repeat independent runs and randomize shape order.
   Record the first reported loss of a single stable outline and whether
   the observer saw two outlines, alternation, or a mixture. A single
   distorted outline still counts as single. Keep shape judgments separate.
3. Treat this as a reported break. One visible image can also arise when
   one eye's view is suppressed. Keep the different reports available for
   separate analysis. [Grove et al. (2014)](https://pubmed.ncbi.nlm.nih.gov/24919351/)
   found that the report used to judge fusion could change with stimulus width.
   [Georgeson and Wallis (2014)](https://doi.org/10.1111/opo.12108) examine
   how fusion and suppression can both contribute to single vision.
4. Use the first level by which at least half of a person's runs on a shape
   have broken. Runs still single at the last level remain above the limit.
   If a training shape's threshold is outside the range, flag that fit.
   Do not extrapolate a missing test threshold.

## Calibration and evaluation

Run from the project root. The first command requires no participant file.

```powershell
python -m computationalExperiments.binocular_rivalry.fusion_transfer
python -m unittest tests.test_fusion_transfer
```

For observed trials use a local CSV with header
`observer,shape,repeat,outcome,peak_px`. Use a participant code, one row per
run, and a unique repeat ID within each observer and shape. Shape names are
`square`, `diamond`, `circle`, `octagon`, and `cross`. Outcomes are `double`,
`alternating`, `mixed`, or `limit` for a run still single at 12. A valid break
is at a positive tested level. Record failed initial alignment separately.

```powershell
python -m computationalExperiments.binocular_rivalry.fusion_transfer --trials participant_sessions/trials.csv --calibrate-on square
python -m computationalExperiments.binocular_rivalry.fusion_transfer --trials participant_sessions/trials.csv
```

The first analysis fits only on squares. The diamond is a rotated square,
so it is also excluded from testing in this split. The second analysis
withholds one family at a time, keeping every repeat and rotation of that
family out of training. For each person and model, convert each training
shape's break to a discrepancy and take the median across training shapes.
Find where each test shape reaches this same cutoff. Only then compare the
predicted offset with the observer's measured break.

Reports go under `outputs/binocular_rivalry/fusion_transfer/participant_sessions/`.
Compare absolute errors on the same evaluable shapes for all models and
report counts of unavailable predictions and observations. Average within
person before comparing people. If any settings are tuned, use only the
training data. A successful fit would support the discrepancy measure as
a predictor of behavior. It would not identify a neural implementation.
