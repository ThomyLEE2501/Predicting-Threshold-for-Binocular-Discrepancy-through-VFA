# Image position and position along a curve

Run these commands from the project root.

```powershell
python -m computationalExperiments.binocular_rivalry.retinal_position
python -m unittest tests.test_retinal_position
```

The default run uses six centers measured from the supplied stereogram. Add
`--screenshot data/local/stereogram.png` to measure them again from the local
copy of the original screenshot. The
experiment writes only measurements and plots to
[the results folder](../../outputs/binocular_rivalry/retinal_position/).

## What the two coordinates add

At fraction $s$ of the distance along a visible curve, $h_x,h_y$ give the
unit tangent and $\kappa$ gives signed curvature in radians per pixel. We keep
the project's scaling for all three. The fourth input is the curve parameter,
scaled as $(8s-1)/0.5$ so that the original seven interior positions have
indices 0 through 6 before division by 0.5. The fifth and sixth inputs are
$x/\sigma$ and $y/\sigma$ in a shared image frame. These are image pixels
used as a proxy for retinal location. A larger $\sigma$ allows more displacement.

The [curve comparison](../../outputs/binocular_rivalry/retinal_position/curves.png)
uses 513 samples on each complete curve and eight sets of 512 random Fourier
features. We kept the original random weights and phases for the existing
inputs. Two rules determine which measurements can interact.

- **Weighted** uses the four or six inputs above. Integrate the cosine vectors
  along each curve, normalize each integral to unit length, then take their dot
  product. Nearby values of $s$ can contribute to the match. This extends the
  seven-sample experiment to a dense grid.
- **Equal** pairs identical values of $s$ before integration. The parameter
  indexes the comparison externally. This reproduces the previous three-input
  result when image coordinates are off and uses five inputs when they are on.

For both rules the direct check uses $\exp(-\|f-g\|^2/2)$ on the same inputs.
With equal positions, a rigid horizontal shift $d$ of an otherwise identical
curve gives $\exp[-d^2/(2\sigma^2)]$. This score cannot distinguish the sign
of $d$. In the weighted comparison the direct check sums all sample pairs and
normalizes by the geometric mean of the two self-comparisons.

## Which square matches, and by how much?

The [square figure](../../outputs/binocular_rivalry/retinal_position/squares.png)
uses the center of each green frame as a supplied origin. The white interior
of each square is the connected region with all three color channels above
235. We use the center of its bounding box. All three pairs' horizontal
midpoints are within half a pixel of the frame center at thresholds of
180, 200, 220, 235, 245 and 250.

We placed a common 20-pixel square outline at each measured center to isolate
position. Every left square competes with all three right squares. For each
tested shift $d$ from −10 to 10 pixels in quarter-pixel steps, move the left
outline by $-d/2$ and the right by $+d/2$. The implementation adds the
corresponding phase offsets to the Fourier features. The best match is the
pair and shift with the largest normalized similarity at $\sigma=4$ pixels.
The offset sign uses the order of the printed panels. Swapping panels negates it.

The [search scores](../../outputs/binocular_rivalry/retinal_position/search.csv)
include four controls. Without coordinates every candidate ties. With only
$x$, every row has some shift that fits. With only $y$, the row is identifiable
but all shifts tie. Together they recover a single row and shift per square.
The midpoint in [the result table](../../outputs/binocular_rivalry/retinal_position/squares.csv)
is computed separately from the matched centers.

The supplied registration, repeated shape and exact grid matches make this
a consistency check. Matching by nearest height and subtracting horizontal
centers also solves it. The calculation leaves the origin of binocular
registration, perceived depth, apparent size and rivalry dynamics open.
