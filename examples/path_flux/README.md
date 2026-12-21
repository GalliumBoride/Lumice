# Direct prism and pyramid path query

This optional viewer sends a literal prism or pyramid face sequence to the public Analyze
API. It avoids a preliminary Monte Carlo discovery run. Both panels use a
point Sun and one refractive index. The axis has uniform azimuth and roll.
The two independent calculations share the mean zenith, geometry and source.
No automatic symmetry expansion, lamp, wavelength mixture or aperture blur
is applied.

After the repository's Windows static Release build, run the following in
a VS 2022 x64 developer shell from the repository root.

```bat
cl /nologo /std:c++17 /EHsc /MT /O2 /utf-8 /Isrc\include examples\path_flux\query.cpp /Fo:build\flux_query.obj /Fe:examples\path_flux\FluxQuery.exe /link build\Release\static\lib\lumice.lib
examples\path_flux\FluxQuery.exe 3-4-5-1 5 90 0.01 1 1.31
examples\path_flux\FluxLab.cmd
```

To repeat the unequal-intercept pyramid check from the height tool, run

```bat
examples\path_flux\FluxQuery.exe 13-5-2 5 90 12 0.45 1.31 1 1.1 0.88 1 1.05 0.96 0.55 0.45 28 33
```

The arguments are the hyphenated face sequence, solar altitude, mean axis
zenith, Gaussian standard deviation (all angles in degrees), prism height
relative to the reference circumdiameter and refractive index. Optionally
append all six side intercepts in label order 3 through 8. To use a pyramid,
also append U, L, upper and lower wedge angles in degrees. The entrance
face can be a cap, a side or a pyramid facet. Use `viewer.py shape.json` to
import one height tool export. The viewer needs Python
3 with Tk. Drag to pan and use the wheel to zoom. Export saves both results
as JSON. Each result includes status, fit and independent check fractions,
three power estimates, effective sample sizes and short great-circle arcs.
The same seed is used for comparisons across settings. The three sets
within one call are independently seeded. Only status 0 has a contour.
See [Path Inspector](../../doc/gui/path-inspector.md#power-contours-at-narrow-and-broad-tilt)
for the numerical definition and rejection criteria.
