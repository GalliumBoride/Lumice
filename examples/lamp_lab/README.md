# Lamp scene experiment

Use a Release build of this branch with Python 3.12, SciPy, NumPy and Pillow. The
optional desktop editor uses Tk. From the repository root on Windows run

```powershell
python examples/lamp_lab/lamp_lab.py --gui
python examples/lamp_lab/lamp_lab.py examples/lamp_lab/scene.json --backend cuda --output build/lamp-images
python examples/lamp_lab/lamp_lab.py examples/lamp_lab/path31582.json --backend cpu --output build/lamp-images
python examples/lamp_lab/verify.py --backend cpu
python examples/lamp_lab/verify.py --backend cuda
```

Use `--engine` to point to a different build of the same branch. The desktop
editor accepts the two example documents and its own saved scenes. Its main
controls are in Chinese. The top row switches examples, opens or saves a scene,
selects the backend and starts rendering. Editing a lamp or population updates
the plan view. The three image tabs refer to the last completed render.

The two-lamp example deliberately puts a sharp boundary between crystal
populations. The other example selects a PBD prism path. Use the last tab to
switch area integration on and off. Set a larger budget for final images.
The saved `scene.json` in each result directory is a composition document.
The per-term subdirectories contain ordinary Lumice scene JSON with the
experimental lamp fields, an unexposed XYZ array, its metadata and a log.

## Coordinates and energy

The eye is at the origin. The horizontal plane is XY, azimuth is measured
from +X towards +Y and height is +Z. Lengths are metres. Extinction is per
metre. The observer-centred range, if positive, limits scatterers. Each group
is a uniform box with its own relative number density, regular prism aspect
ratio, axis zenith angle and Gaussian spread in degrees. Azimuth and roll
are uniform. Populations and lights add linearly even when they overlap.
Each lamp has a centre, radius, spectral preset, relative power and an
optional standard Lumice beam in the JSON. Zero radius keeps a point source.

For each pair of lamp and crystal population, the CLI traces one direct
term and, when enabled, one reflected term. Each term receives
`rays_per_term` proposals. A positive `seed` gives all terms the same
random stream for repeatable comparisons and forces a single CPU worker.
Choose zero for ordinary worker scheduling. Check the actual routed backend
and any fallback in `results.json`. Total cost grows with the number of terms.

At a scattering distance b the engine checks `b * sky` against all three
box coordinates. With a ground plane the entire lamp and observer must be
above it and scatterers below it are excluded. For the reflected term the
engine draws a point L in the lamp volume and a point G uniformly on a finite
horizontal snow rectangle. The intensity of the virtual source at G relative
to the original lamp is

```
albedo * patch_area * max(0, -unit(G-L).z) * exp(-extinction * |G-L|)
    / (pi * |G-L|^2) * max(0, unit(P-G).z)
```

The beam gates L to G. Lumice's placement solver handles G to P to the eye,
including attenuation on those two segments. This experiment has one ice
scattering, one optional prior Lambertian ground reflection, uniform extinction,
no obstacles or inter-reflections, and no direct visible lamp or ground surface.
The reflective patch is finite even though the plane clips the whole scene.
Snow currently requires a continuous tilt distribution. Large, sparsely
illuminated patches can be noisy.

Use `total.npy`, `direct.npy` and `snow.npy` for measurements. All use the
same normalized linear XYZ scale as CLI `--format npy --raw-normalization normalized`.
The compositor multiplies each term by lamp power and relative crystal density
before summing. All three PNGs share the same preview scale computed from the
combined image, followed by a soft roll-off and sRGB encoding. Different runs
can have different preview scales.

## Conditional entry area

For one supported directed prism the air tangents t and z determine all
internal propagation directions. Unfolding the prism gives an interval for
entry y, a linear vertical strip at each side crossing and, on basal exit,
three strips defining the final hexagon. Clip these in physical entry-face
coordinates. The resulting convex polygon's area replaces the entry-position
proposal weight. The angular Jacobian already includes the incidence cosine.
The ordinary tracer checks an interior representative and evaluates the
interface weights. Unresolved, very thin or ill-conditioned intersections
keep the original proposal. The switch leaves the wavelength, direction and
placement samplers intact. Compare noise at fixed time as well as time at
fixed proposal count. A larger accepted fraction also costs more placements.

## Direction sampling and the height explorer

The optional `guide_direction` switch uses a 32 by 32 grid of aperture times
scalar Fresnel power at a reference index of 1.31, including the proposal
Jacobian. The table only proposes directions. The integration uses the
actual index at the sampled wavelength and the realized integer probability
of each cell. Keep `integrate_entry` enabled for this experiment.

- Use `guided31582.json` for a regular prism on CPU or CUDA.
- Use `pyramid1352.json` for a truncated pyramid with unequal side distances.
  The CPU and CUDA backends handle one deterministic population with a positive 2–7 hit
  literal path filter. It uses actual compact face indices, including the
  upper and lower cone faces. The ordinary trace verifies the selected point.
- `python height_lab.py` opens the height explorer and scene transfer tools. Use
  `python path_heights.py height_cases.json --survey 16 --output heights.json`
  to export the intervals and supporting contact coordinates. These two
  utilities require NumPy and SciPy. Run `python verify_heights.py` for
  analytic and direct next-face checks.

The height tool selects one literal in the crystal frame. The entrance
normal is N. The unit tangent T follows increasing azimuth, with +x as
the polar convention. The other tangent is B = N cross T. The two air
components along T and B are t and z. On a prism side B is vertical.
For a cone face z is a local coordinate. The reported entry_z is always
the actual vertical coordinate of the contact.

For fixed face distances, wedge angles, incident direction and index, all
contacts are affine in the entry position, H (the prism height), U and L
(the upper and lower relative truncations). Half-space inequalities enforce
forward travel and finite contacts. The LP checks strict feasibility before
projecting the closure. HU, HL and UL are slices with the remaining shape
parameter fixed. Hz plots H against the vertical coordinate of the entry.
The visualization clips H to plot_H_max, the one-dimensional LP does not.
At an apex or a vanishing face, inspect the strict test on the chosen shape.
The model uses ideal planes and does not reproduce floating point apex snaps.
The two regular special cases have analytic direction-free bounds. For
other paths `sampled_inner_only` reports the union of certified intervals
for the directions actually tried. Gaps do not prove impossibility.

## All-direction height bounds and finite lights on 5.2

From this folder, run

```powershell
python height_bounds.py height_cases.json --boxes 127 --output bounds.json
python lamp_flux.py height_cases.json --case 0 --tilt 12 --full-sky --backend cuda
python lamp_flux.py height_cases.json --case 2 --tilt 0.01 --backend cpu
python verify_bounds.py
python verify_matrix.py --full-sky --output results/sky
python verify_matrix.py --output results/crop
```

The height explorer retains the fixed direction plots. The all-direction
button also computes an H band with the middle height free, U and L held
fixed. The transfer controls send one literal to the public Analyze query
or to the finite lamp editor. The lamp template uses D65, a 20 m source,
a 0.15 m radius and axis zenith 90°. Edit these in the lamp scene. Its
zenith standard deviation is independent of the local entrance direction.
A blank symmetry field means the literal alone. PBD expands the orbit.

After refraction, write the internal direction as a positive scalar
times F(1,x,y), with the inward normal and both tangents as columns of F.
Each reflection left-multiplies F by its Householder matrix. All legs
therefore share the same slopes. Necessary entrance disk and exit
transmission inequalities are enclosed by tangent half-planes. For each
convex slope cell use scaled contacts P = p/(1+H) and s = 1/(1+H), so every
crystal plane has an affine offset. On each leg the three components of
F-transpose times the contact difference must belong to the cone of the
cell. Allowing the slope to vary between legs gives an LP relaxation.
Minimizing and maximizing s gives an outer interval. Subdivision narrows
these intervals. An endpoint s=0 represents a potentially unbounded H.
The inner union uses only common-direction rays checked against every
face by the fixed-direction LP. Endpoints denote closures. Unresolved
intervals remain visible even if only one side admits a witness.
This uses floating point HiGHS tolerances and ideal planes. The numerical
enclosure is not a formal proof for ill-conditioned shapes.

Given H, the solver retests up to 64 float-rounded directions for strictly
positive clearance. Only verified pairs can guide the 32 by 32 proposal.
The finite lamp renderer keeps all bins and reserves 1/32 of the proposal
for uniform draws in its normalized coordinates. The integer CDF includes
each cell area. The actual optical calculation still uses 5.2 wavelength
sampling. The input n is a reference for finding witnesses. No directions
or heights are removed by this prepass. The editor caches results for
repeat rendering with the same shape, path, index and box budget.

## What the two flux displays measure

The point-Sun viewer measures optical path power at a single refractive
index. The lamp view uses linear CIE Y at the observer for a specified
scene. Choose the full-sky option for a 2:1 rectangular 4π projection.
Otherwise the percentage applies only to the current perspective crop.
In both cases one simulation ranks pixels, another sets a threshold, and
two untouched simulations measure coverage of that fixed mask. Smoothing
only orders the pixels. The cut and coverage use unsmoothed pixel sums.
For 4π the kernel uses spherical distance and wraps across longitude.
The smoothing parameter defaults to four pixels, measured along latitude
on the sphere. A separate mask fitted to the second pair tests spatial
overlap by solid angle. No retuning uses the held-out fractions.

A single direct lamp, a single prism population and a literal side-face
prefix followed by exit 1 or 2 also yield an axis diagnostic. The axial
component has the same sign on both external legs. The vector from an
emitting point to the eye must share that sign. For lamp elevation a and
angular radius r, a necessary condition on the axis zenith is
abs(zenith - (90 + sign*a)) < 90 + r, in degrees, where sign is +1 at exit
1 and -1 at exit 2. The report gives the infimum of the shift away from
the mean in degrees and in units of the configured spread, when positive.
This only diagnoses geometry. A Gaussian has no hard angular cutoff.

The display accepts only positive, distinct frames, positive thresholds,
at least four selected pixels, both calibrations at most 91%, two checks
within 88–92% and within two percentage points of each other, a total-Y
coefficient of variation at most 15% and mask overlap at least 85%.
These are display safeguards. They do not imply a statistical confidence
level. Invalid results still have diagnostics in flux.json. The primary
data are total.npy, Y-1.npy through Y-3.npy and mask.npy. The SVG
follows exact pixel edges. The light editor also exports the scene,
individual runs, previews and domains.json.

## GPU and light contributions

Run `python verify_cuda.py --output results/comparison` on a CUDA build.
The test checks the selected backend and the convex path diagnostic. It
compares independent renders, so it expects statistical agreement.
Use `python verify_matrix.py --pyramid cuda --full-sky --output results/sky`
for the full-sphere checks. Metal uses its ordinary estimator. The editor
selects the CPU in automatic mode on macOS for this geometry.

In the contribution table each row corresponds to a lamp, a crystal
population and either direct light or a single snow reflection. Only the
two validation runs contribute. The share of total Y, captured fraction
and share of enclosed Y pool both runs. All terms use one region calibrated
on separate runs. The signed change is (B - A) for that term divided by
the mean of both scene totals. The changes sum to the fractional change
in scene Y. A rejected contour still reports totals and changes, suppressing
region statistics. A stable aggregate need not imply stable individual terms.
The raw checks and shares are in the contributions array of flux.json.
