# Tile size and the 180° ± 37° phase rule of checkerboard metasurfaces: data and code

Suleyman Burak Celik, Secretariat of Defence Industries (SSB), ORCID [0000-0001-9081-1146](https://orcid.org/0000-0001-9081-1146). Version 1.1.1. DOI of all versions: [10.5281/zenodo.25760830](https://doi.org/10.5281/zenodo.25760830).

![One surface, the phase rule and the phase margin](overview.png)

This archive accompanies the article *Tile size and the 180° ± 37° phase rule in checkerboard metasurfaces for radar cross section reduction* by S. B. Celik (manuscript, 2026; full reference to be added). Equation, table, figure and section numbers refer to the submitted manuscript.

**Question.** A checkerboard metasurface reduces the specular reflection by 10 dB if its two cells reflect with a phase difference of 180° ± 37°. This rule uses infinite uniform arrays. How much must the window be narrowed for a tile of the size a?

**Answer.** Among 1314 square-patch surfaces with tiles between λ and 1.5λ which obey the rule, 676 miss 10 dB. The error of the average of the two cells is below 0.50λ/a in 95% of the square-patch surfaces and below 0.51λ/a in 95% of the circular-patch surfaces. The phase deviation from 180° must then be below **2 arcsin(0.316 − 0.50λ/a)**, which is 7.6° for a = 2λ, 17° for a = 3λ and 22° for a = 4λ. Of the 562 surfaces of the present set accepted by this margin, 560 meet 10 dB.

## Test your own surface in two minutes

**Without installing anything:** open `try_in_browser.html` (one file, works without internet). It solves your own square-patch surface in the browser, shows the 3030 surfaces of the article and recalculates printed numbers. The same page is at https://sburakc.github.io/checkerboard-tile-size/.

With Python 3.10 or newer:

    python -m pip install -r requirements.txt

**1. Only the phases of the two cells are known** (from any simulator). No package is needed:

    python phase_margin.py --a 2.4 --phase1 -52 --phase2 118

prints the margin for this tile size and whether the pair is accepted. Add `--mag1 0.95 --mag2 0.88` for lossy cells.

**2. The dimensions are known.** The complete checkerboard is solved in about a second (circles: some seconds to a minute):

    python code/solve_checkerboard.py --shape square --p 0.26912 --h 0.08611 --er 3.7136 --w1 0.55734 --w2 0.89028 --n 4

`p` and `h` are divided by the free-space wavelength, `w1` and `w2` (widths, or diameters with `--shape circle`) by p, and a tile has n × n patches. `--loss 0.01` adds a loss tangent and `--json` gives machine-readable output. The output contains the phase deviation, the reduction expected from the cells, the margin and the true reduction.

**3. The band** of a surface with fixed dimensions, with its own tile and with a tile of twice the size:

    python code/band_scan.py --p 0.3062 --h 0.0382 --er 2.696 --w1 0.7640 --w2 0.9128 --n 4

`python example.py` solves the cells of Fig. 1 in tiles of four sizes (about 1 s). In your own code:

```python
import sys; sys.path.insert(0, 'code')
from phase_margin import phase_margin
from square_solver import checkerboard
s = checkerboard(p=0.28, h=0.06, er=4.4, w1=0.40, w2=0.6866, n=5)
print(s['phase_deviation_deg'], s['reduction_dB'], phase_margin(s['tile_size']))    # opposite phases, but only 8.0 dB
```

## Reproduce the article

    python reproduce_tables.py             # printed numbers of the abstract, Secs. 2-6, Tables 1-3 and the captions (about 5 s)
    python figures/make_figures.py         # Figs. 2-8 into figures/output/ (about 5 s)
    python tests/test_phase_margin.py      # 8 tests of the closed form and of the stored data (1 s)
    python tests/test_solvers.py           # 9 tests: every solver against stored surfaces (about 30 s; --fem adds the finite elements)
    python code/resolve_set.py --set square --processes 4      # solves the 2314 square-patch surfaces again (about 5 min)

Each line of `reproduce_tables.py` shows the place, the printed value, the value found and PASS or FAIL. The output of a complete run is stored in `reproduce_tables_output.txt`.

| Part of the article | Data in `data/` | Code |
|---|---|---|
| Eqs. (6), (7) | | `phase_margin.py` |
| Fig. 1 | `figure1_surface.npz` | `code/surface_field.py`, `figures/figure1_view.py` |
| Eq. (4), Sec. 4.3, shares of the patches | `edge_shares.csv` | `code/patch_shares.py` |
| Table 1 | `published_tiles.csv` | |
| Secs. 3, 4.1, 4.2, Figs. 2, 3 | `square_surfaces.csv`, `circular_surfaces.csv` | `code/square_solver.py`, `code/circular_solver.py` |
| Sec. 3.3, Table 2 | `second_code_comparison.csv`, `fem_runs.csv`, `fem_first_group.csv`, `fem_small_surfaces.csv` | `code/second_code.py`, `code/finite_element.py` |
| Sec. 4.3, Fig. 4 | `stripe_errors.csv` | `code/stripe_solver.py` |
| Sec. 4.4, Fig. 5 | `wave_families.csv`, `wave_series.csv`, `guided_waves.csv`, `wave_periods.csv` | `code/stripe_solver.py`, `code/guided_waves.py`, `code/wave_analysis.py` |
| Sec. 4.5, Fig. 6, Table 3 | `square_surfaces.csv`, `circular_surfaces.csv`, `failure_sensitivity.csv` | `phase_margin.py`, `reproduce_tables.py` |
| Sec. 4.6, Fig. 7 | `band_designs.csv`, `band_scan.csv`, `band_example.csv`, `band_check_L7.csv` | `code/band_scan.py` |
| Sec. 4.7, Fig. 8 | `oblique_surfaces.csv`, `oblique_draws.csv`, `finite_arrays.csv` | `code/oblique_solver.py`, `code/finite_array.py` |

`DATA_CARD.md` explains every file, column and unit, the time convention, the measured agreement of the codes and the computational effort.

## Scope and limits

* The margin is a rule for the selection of the cells. It was found from square and circular patches on one grounded layer with p between 0.20λ and 0.33λ, h between 0.03λ and 0.10λ, a relative permittivity between 2.2 and 4.4 and a loss tangent of 0 or 0.01. The final surface must be solved once in any case.
* A surface above the curve is not a poor design. 72% of the surfaces which meet 10 dB are above it; the cells alone cannot decide there.
* The constant 0.50 is the 95% level of the square-patch surfaces of the present set, not a bound. Two accepted surfaces fail, and both are in the files.
* The solvers treat perfectly conducting patches of zero thickness on an infinite layer; the finite array has a finite number of patches on an infinite grounded layer.

## Versions

* **1.1.1** corrects the row of Shao et al. in `data/published_tiles.csv` (Table 1). The solutions, the codes and all results are unchanged.
* **1.1.0** adds the finite element solutions of 24 surfaces of the first group.
* **1.0.0** is the first version.

## Licence and citation

The scripts are under the MIT licence (`LICENSE`), the data under CC BY 4.0 (`LICENSE-DATA.md`). Please cite the article and this record (`CITATION.cff`).
