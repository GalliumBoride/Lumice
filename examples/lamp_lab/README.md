# Lamp scene experiment

Use a Release build of this branch with Python 3.12, NumPy and Pillow.
The height solver and guided examples also use SciPy. The optional
desktop editors use Tk. From the repository root on Windows run

```powershell
python examples/lamp_lab/lamp_lab.py --gui
python examples/lamp_lab/lamp_lab.py examples/lamp_lab/scene.json --backend cuda --output build/lamp-images
python examples/lamp_lab/lamp_lab.py examples/lamp_lab/multi_path.json --backend cuda --output build/lamp-images
python examples/lamp_lab/lamp_lab.py examples/lamp_lab/path31582.json --backend cpu --output build/lamp-images
python examples/lamp_lab/verify_scene.py
python examples/lamp_lab/verify.py --backend cpu
python examples/lamp_lab/verify.py --backend cuda
```

The editor and command line use the same compositor. It looks for Lumice
in `build/cmake_install/static`, then `build/Release/static/bin`, then beside
the example or in its parent folder. Use `--engine` for an explicit path.
Each component uses the upstream CLI invocation

```powershell
Lumice render -f scene.json -o . --format npy --raw-normalization normalized --backend auto -v
```

A positive seed adds `--seed N`. For an explicit backend, the runner checks
the final Stats line and fails on fallback. `auto` preserves the engine's
choice for ordinary and standard raypath sampling. The editor opens its own
composition documents. The per-term subdirectories contain Lumice scene
JSON, the XYZ array, its metadata and a log.

| Example | Lamp and path selection |
|---|---|
| `scene.json` | Two lamps, two adjacent crystal populations and a snow patch. No raypath filter. |
| `multi_path.json` | The same lamps, populations and snow with a guided union of 3-5 and 1-3. |
| `path31582.json` | One literal 3-1-5-8-2 with the built-in raypath sampler. |
| `guided31582.json` | The same literal with experimental entry integration and direction guidance enabled. |
| `pyramid1352.json` | Guided 13-5-2 on a truncated pyramid with unequal side distances. |

Use the rendering tab to change the path and sampling options. A blank
path with both sampling switches off produces an unfiltered scene.
For alternatives, enter `3-5 | 1-3` in the path field or open **双灯多路**.
Spaces are optional. Each alternative is a complete sequence of faces.
The compositor sends one native `complex` OR filter per term. Two lamps
and two populations with snow still cost eight terms, each with its own
`rays_per_term` budget shared across the alternatives. A ray matching
more than one alternative contributes once. The contribution table
reports the union for each lamp, population and transport term.

An empty symmetry selects literal paths. Setting `PBD` on the parent
applies the same symmetry expansion to all alternatives. Each path must
fit `max_hits` and the faces available on every population. Entry
integration requires 2 to 7 faces per path. A union skips the single-path
height prepass, explicit direction seeds and the axis diagnostic. The
direction guide remains available for supported unions. If the engine
falls back to ordinary tracing while integration or guidance was requested,
the runner reports the missing optimization. Turn both switches off to
allow ordinary tracing with the same filter.

The sampling options default to off. A request for direction
guidance implies entry integration when the latter key is absent.
Explicitly disabling entry integration while requesting a guide is invalid.
For a controlled comparison, keep the shape, camera, path, symmetry,
source and seed fixed and change only the two sampling options.

`verify_scene.py` exercises scene assembly, CLI arguments, explicit
backend checks and linear superposition using a simulated CLI response.
`verify.py` checks the actual renderer, including spatial partitioning,
snow albedo and additivity.

## Coordinates and energy

The eye is at the origin. The horizontal plane is XY, azimuth is measured
from +X towards +Y and height is +Z. Lengths are metres. Extinction is per
metre. The observer-centred range, if positive, limits scatterers. Each group
is a uniform box with its own relative number density, fixed prism or
pyramid geometry, axis zenith angle and Gaussian spread in degrees. Azimuth and roll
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

After rendering, the contribution table reports each lamp, population and
light transport term using the same simulation as the preview. The
`terms` array in `results.json` gives its gain, weighted linear Y pixel
sum and share of the composite Y. The share is null if no light reached
the selected camera. A full-sky rectangular camera uses a 2:1 image.
A perspective image measures only its field of view.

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
keep the original proposal. Entry integration alone keeps the direction proposal for supported regular
prisms. The wavelength and placement samplers still run in the engine. Compare noise at fixed time as well as time at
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

## All-direction height bounds and finite lights

From this folder, run

```powershell
python height_bounds.py height_cases.json --boxes 127 --output bounds.json
python lamp_lab.py guided31582.json --backend cuda
python lamp_lab.py pyramid1352.json --backend cpu
python verify_bounds.py
python verify_matrix.py --full-sky --output results/sky
python verify_matrix.py --output results/crop
```

The height explorer retains the fixed direction plots. The all-direction
button also computes an H band with the middle height free, U and L held
fixed. The transfer button sends the current literal and shape to the lamp
editor, with both optional sampling switches off. The lamp template uses D65, a 20 m source,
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
or heights are removed by this prepass. For guided scenes the compositor
caches the prepass for repeated renders with the same shape, path,
index and box budget. `height_boxes` defaults to 31. Use zero to omit
this prepass and keep any explicit `direction_seeds`. With a positive
budget the computed witnesses replace previous seeds. Bounds and
witnesses are written to `domains.json`.

## Axis diagnostic

A single direct lamp, a single prism population and a literal side-face
prefix followed by exit 1 or 2 also yield an axis diagnostic. The axial
component has the same sign on both external legs. The vector from an
emitting point to the eye must share that sign. For lamp elevation a and
angular radius r, a necessary condition on the axis zenith is
abs(zenith - (90 + sign*a)) < 90 + r, in degrees, where sign is +1 at exit
1 and -1 at exit 2. The `axis_requirement` record in `results.json` gives the infimum of the shift away from
the mean in degrees and in units of the configured spread, when positive.
This only diagnoses geometry. A Gaussian has no hard angular cutoff.

## GPU checks

Run `python verify_cuda.py --output results/comparison` on a CUDA build.
The test checks the selected backend and the convex path diagnostic.
It compares integrated Y and first directional moments from independent
renders. `verify_matrix.py` records each path at two tilt spreads,
its computed height intervals and the camera Y sum from a single render.
Use `python verify_matrix.py --pyramid cuda --full-sky --output results/sky`
for full-sphere checks.

Metal supports the built-in lamp estimator and entry integration on
supported single regular prism paths. For a multi-path filter, Metal
uses ordinary tracing. The editor and CLI select CPU in automatic mode
on macOS for direction guidance, general convex integration or multi-path
integration. An explicit Metal request for those optimizations is rejected
before tracing.
