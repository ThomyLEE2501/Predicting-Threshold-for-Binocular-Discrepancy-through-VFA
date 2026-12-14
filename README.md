# VFA contour encoding for binocular vision

This folder contains the binocular experiments using vector function architecture
(VFA) to compare contours across the two eyes. Run commands from this folder.
The Python modules, saved results and study inputs are local to this workspace.

## Experiments

| Starting point | What it does |
|---|---|
| [Fusion thresholds](computationalExperiments/binocular_rivalry/fusion_transfer.md) | Predicts thresholds on held-out shape families. The saved example assumes a threshold for a square. |
| [Public rivalry data](computationalExperiments/binocular_rivalry/public_context.md) | Compares target disappearance across displays from Hasegawa and Kondo. The outcome is time hidden during each trial. |
| [Retinal position](computationalExperiments/binocular_rivalry/retinal_position.md) | Adds image coordinates to the parameter along each curve and checks matching on the three-square stereogram. |
| [Whole curves](computationalExperiments/binocular_rivalry/whole_curve.py) | Compares two complete views of a single curve. |
| [Earlier fragment comparison](computationalExperiments/binocular_rivalry/contour_probe.py) | Scores possible joins between line fragments. This is separate from the whole-curve experiments. |

Open the [interactive taper demonstration](demos/binocular-taper.html) in a browser
to adjust the two trapezoids and see their average. The [saved results](outputs/binocular_rivalry/)
include plots and CSV tables.

## Run locally

The included Python 3.12 environment is ready to use in this folder. These
PowerShell commands check the installation and run the tests.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Each command below regenerates its own results in `outputs/binocular_rivalry/`.

```powershell
.\.venv\Scripts\python.exe -m computationalExperiments.binocular_rivalry.fusion_transfer
.\.venv\Scripts\python.exe -m computationalExperiments.binocular_rivalry.public_context data/hasegawa.zip
.\.venv\Scripts\python.exe -m computationalExperiments.binocular_rivalry.retinal_position
.\.venv\Scripts\python.exe -m computationalExperiments.binocular_rivalry.whole_curve
.\.venv\Scripts\python.exe -m computationalExperiments.binocular_rivalry.contour_probe
```

The two shared code folders, [contour_models](contour_models/) and
[recovery_from_grayscale_quantization](computationalExperiments/recovery_from_grayscale_quantization/),
contain copies of the modules these experiments import. Changes here stay local.
The original animal-image benchmarks and their assets remain in the contour project.

The public study uses `data/hasegawa.zip`. The optional `data/local/stereogram.png`
contains the supplied screenshot. Both inputs and any `participant_sessions/`
directories are excluded from version control. The default retinal experiment
uses the recorded centers, so it also runs without the screenshot.

To recreate the environment in a fresh folder, use Python 3.12 and the
[package versions](requirements.txt) tested here.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
