# Data card

## Conventions
* **Units.** Lengths are divided by the free-space wavelength λ, patch widths and diameters by the period p. Angles are in degrees. `tile_size` is a = n p.
* **Fields.** The incident electric field is along x with unit magnitude, and reflection coefficients refer to the plane of the patches. `power` is |R|², the specular power divided by the incident power, and the reduction is −10 log₁₀(`power`) dB. A surface meets 10 dB if `power` ≤ 0.1.
* **Time convention.** The codes and all stored complex numbers use exp(−iωt). The article uses exp(+jωt). The stored reflection coefficients, errors and fields are therefore the complex conjugates of the quantities of the article. Powers, magnitudes, phase deviations and shares are the same in both. `figures/make_figures.py` takes the conjugates for Fig. 4(b), so the figure follows the article.
* **Loss.** The complex permittivity is ε_r(1 + i tan δ) in this convention, with the loss tangent in `loss_tangent`.
* **Phase deviation.** Δ = |180° − |arg Γ₁ − arg Γ₂||, where Γ₁ and Γ₂ belong to the infinite uniform arrays of the two cells.
* **Numbers.** CSV files contain the numbers of the computation records as they were written, without rounding for this archive. Columns with few digits had few digits in the records. Complex numbers are split into `_re` and `_im`.
* **Identifiers.** Square patches: `A<pair>_<n>_<loss>` in the first group (loss 0 or 1 for a loss tangent of 0 or 0.01) and `B<number>` in the second group. Circular patches: `C<number>` (a < 1.5) and `D<number>`. The same identifier is used in all files.

## Surfaces
**`square_surfaces.csv`** (2314 rows). All square-patch surfaces of the article, with the failures.

| Column | Meaning |
|---|---|
| `group`, `family` | 1: λ ≤ a ≤ 1.5λ, n = 4, 5, 6; 2: 200 families with one surface in each interval of 0.5λ from 1.5λ to 4λ. A family has one pair of cells, and its surfaces differ in n or in the loss tangent |
| `n`, `tile_size`, `period`, `thickness`, `permittivity`, `w1_over_p`, `w2_over_p`, `loss_tangent` | geometry |
| `phase_deviation_deg`, `gamma1_magnitude`, `gamma1_phase_deg`, `gamma2_*` | uniform cells, seven functions per direction (L = 7) |
| `R_re`, `R_im`, `power`, `total_power`, `propagating_orders`, `unknowns` | checkerboard, L = 7. `total_power` is the sum over the propagating orders (1 without loss) |
| `*_L5`, `*_L8` | the same with five and eight functions; eight functions for 23 surfaces of the second group |

For the first group 1504 surfaces were solved. In 190 of them the phase deviation is above 37°. These surfaces do not obey the phase rule, are not used in the article and are not contained here.

**`circular_surfaces.csv`** (716 rows). The same for circular patches (`d1_over_p`, `d2_over_p`), polynomial degree 9. `delta_*` is δ = R − (Γ₁ + Γ₂)/2. `*_degree5` and `*_degree7` are given for the 216 surfaces below 1.5λ.

**`stripe_errors.csv`** (2314 rows). `R0` = (Γ₁ + Γ₂)/2, `delta` of the checkerboard, `delta_x` and `delta_y` of the two stripe surfaces (stripes which alternate along x and along y). `power_cells_only` = |R₀|², `power_with_stripes` = |R₀ + δ_x + δ_y|². `total_power_x`, `total_power_y`, `residual_x`, `residual_y` (relative residual of the iterative solution) and `unknowns_*` belong to the stripe solutions.

**`edge_shares.csv`** (2314 rows). Division of δ among the patches with eq. (4), computed with five functions and 96 harmonics per period (`power_L5_C96`). `identity_residual`: difference of the two sides of eq. (4). `edge_area_share`: part of the patches which are next to a tile edge. `edge_net_share`: their net share in δ. `edge_magnitude_share_over_area_share`: their share in the sum of the magnitudes divided by the area share. `second_ring_net_share`: net share of the next ring.

## Oscillation with the tile size
* **`wave_families.csv`** (35 families, also in `square_surfaces.csv` with other n). `original_loss_tangent`: loss tangent of the series used for the period. `oscillation_*`: root mean square of (δ_x + δ_y)a around its mean over n; `mean_abs_*`: magnitude of the mean; `half_resolution`: half of the resolution of the Fourier transform in units of β/k.
* **`wave_series.csv`** (3639 rows). δ_x and δ_y for every n between 4λ and 16λ, for the loss tangents 0 and 0.05 (3032 rows) and, for the families with an original loss tangent of 0.01, also for this value (607 rows).
* **`guided_waves.csv`** (70 rows). β/k of all guided waves of each uniform cell between `search_min` and `search_max` along x and y, for waves which couple to the stripes with E along x. Several values are separated by a space. `grid_intervals`: 256 or 512 intervals of the search.
* **`wave_periods.csv`** (70 series). `wavelength_over_T`: largest peak of the transform of a δ_x or a δ_y; `peak_share`: its share in the variation; `used` = 0 near the light line; `nearest_beta_over_k`: nearest guided wave; `result`: `match`, `no_match`, `no_mode` or `light_line`.

## Band, oblique incidence and finite arrays
* **`band_designs.csv`** (60 surfaces of the first group). **`band_scan.csv`** (4920 rows): `step` 0 to 40 for f/f₀ = 0.8 to 1.2; `tile_factor` 1 is the tile with n and 2 that with 2n cells; `tile_size` is given at the frequency of the row; five functions. **`band_check_L7.csv`**: 220 of these points with seven functions. **`band_example.csv`**: the surface of Fig. 7(a) with a step of 0.0025 and seven functions.
* **`oblique_surfaces.csv`** (400 rows, 100 for each angle and polarization). Cells and checkerboard at the same angle; the plane of incidence is the xz plane. `power` contains the specular co- and cross-polarized parts. **`oblique_draws.csv`** (610 rows): the surfaces of the first group in the random order in which they were tried, with the phase deviation at the angle and `accepted` = 1 for Δ ≤ 37°.
* **`finite_arrays.csv`** (100 rows). Arrays of 6 × 6 tiles on an infinite grounded layer. `power_finite`: backscattered power relative to a perfect conductor with the area of the array; `power_infinite`: |R|² of the infinite surface; both with seven functions and, in `*_L5`, with five. `residual`, `iterations`: iterative solution.

## Verification and sensitivity
* **`second_code_comparison.csv`**. Values of the main solution (`main_*`) and of the separately written code (`second_*`) for Table 2: stripe errors, specular power of circular patches, phases of circular cells (degrees, in `*_re`) and specular power at oblique incidence. The second code was run again with the version of this archive. At oblique incidence the second code was first run with a coarse spectral sum (L = 4, 24 harmonics per period, `oblique_specular_power`). The decision on 10 dB was the same for all 12 surfaces, but the power differed by up to 0.078. All 12 surfaces were then solved again with 32 harmonics (`oblique_specular_power_finer`). Table 2 gives these values. The largest difference is 0.0074, and it is below 0.0014 for the other 11 surfaces, and the decisions are the same again.
* **`fem_runs.csv`** (102 runs). Finite element solutions of 46 surfaces of the article (`used_in_article` = 1: the 44 surfaces of Table 2 and the two surfaces of the example in Sec. 4.1) and the other meshes of the same surfaces. The rule for the value of the article was fixed before the runs: the mesh of the third order with two edge layers for n ≤ 9 and that of the second order for n ≥ 10. If the mesh generator failed, the run was repeated with the next value of a fixed list of edge mesh sizes (`edge_mesh_size`). One surface with n = 9 uses the second order because the third order exceeded the memory. One surface with n = 10 uses the third order with one layer because the power error of the second-order solution was above 0.01. The 44 surfaces were drawn at random from the lossless surfaces between 1.5λ and 3λ with separate quotas for surfaces which meet and miss 10 dB, so the fraction of failures among them is not an estimate for the set. `above_3_wavelengths`: four further surfaces between 3λ and 3.5λ, which were solved only with the second order and are not used in the article.
* **`fem_first_group.csv`** (24 rows, added in version 1.1.0). Finite element solutions of 24 lossless surfaces of the first group (λ ≤ a ≤ 1.5λ). They were drawn at random before the runs (numpy `default_rng(20261230)`, without replacement, from the lossless surfaces of the group in the order of `square_surfaces.csv`), and none was replaced. The settings are those of the third-order runs above.
* **`fem_small_surfaces.csv`**. The cells of four surfaces in small tiles (n = 3 or 4) with increasing polynomial degree and the moment-method value with sixteen functions.
* **`failure_sensitivity.csv`**. The two accepted surfaces which fail, with other loss tangents, frequencies and numbers of functions.
* **`published_tiles.csv`**. Tile sizes of Table 1, divided by the free-space wavelength, taken or derived from the cited articles. `tile_size_low` is the smallest tile at the lower end of the reported band, `tile_size_high` is the largest tile at the upper end, and `largest_tile_at_lower_end` is the largest tile at the lower end. Version 1.1.1 corrects the row of Shao et al. (cells of 6 mm, 17.18 GHz to 33.80 GHz with 2 × 2 cells and 17.13 GHz to 33.89 GHz with 10 × 10 cells) and adds the last column. No computed result uses this file.
* **`figure1_surface.npz`**. The surface of Fig. 1 (`surface_id`), solved with `code/surface_field.py`: Floquet harmonics `Ex`, `Ey`, `Ez` of the scattered field just above the patches for the wavenumbers `wavenumber` (m/T, in units of 1/λ) with `kz`; `current_coefficients` of the patch currents (`surface_field.patch_current` evaluates them); `share_percent` of each patch in δ (100 for the complete period; the figure shows twice this value), `share_complex`, `tile_index` and `delta`. This solution has four functions; `reduction_dB_main_code` is the value of the main solver.

## Agreement of the codes with the stored results
The solvers of this archive were rewritten with English names from the programs of the article. The stored numbers come from the original programs, and the following differences were measured with the code of this archive.

| Solver | Solved again | Largest difference |
|---|---|---|
| `code/square_solver.py` | all 2314 square-patch surfaces | 3.7 × 10⁻¹³ of the power |
| `code/circular_solver.py` | all 716 circular-patch surfaces | 5.4 × 10⁻¹¹ of the power |
| `code/stripe_solver.py` | all 2314 pairs of stripe surfaces | 4.0 × 10⁻¹⁶ of δ_x and δ_y |
| `code/oblique_solver.py` | all 400 surfaces at oblique incidence | 0 of the power |
| `code/finite_array.py` | 40 finite arrays with seven functions | 0 of the power |
| `code/guided_waves.py` | 3 families | 0 of β/k |
| `code/patch_shares.py` | 6 surfaces | 0 |
| `code/surface_field.py` | the surface of Fig. 1 | 4.3 × 10⁻¹⁶ of the field |
| `code/finite_element.py` | 2 small surfaces | 9.9 × 10⁻¹² of the power |

The discretization error is much larger: 0.0028 at most between five and seven functions (square patches) and 0.0003 between the degrees 7 and 9 (circular patches). The tests use a limit of 10⁻⁹ for the power, because the last digits depend on the linear algebra library.

## Computational effort
One process with one thread for each solution, other jobs running at the same time, on an Apple M5 Max with 18 cores and 36 GB of memory. The times were stored with the runs. The time of the second code belongs to the run with this archive.

| Set | Solutions | Unknowns | Time |
|---|---|---|---|
| Square patches, first group | 1504 checkerboards with L = 7 (1314 used), also with L = 5 | 784–1764 for L = 7 | 180 s in total, median 0.11 s |
| Square patches, second group | 1000 checkerboards with L = 5 and 1000 with L = 7; 23 with L = 8 | up to 7226, 14 162 and 18 496 | 190 s, 509 s and 13 s; longest 3.7 s |
| Circular patches | 510 checkerboards of the degree 9 (500 used); 216 smaller ones with the degrees 5, 7 and 9 | 1130–16 896; 720–1620 | 1488 s; 257 s |
| Stripe surfaces | 2 × 2314 | up to 834 | 89 s |
| Stripe series up to 16λ | 2 × 3639 | up to 3284 | 1302 s, with 219 further points which are not used |
| Guided waves | 35 families (70 cells), two search grids | 49–51 | 122 s |
| Band | 4920 checkerboards, 220 repeated with L = 7, 322 for the example | up to 3601 for L = 5 | 0.04 s per solution (sample of 164) |
| Oblique incidence | 400 checkerboards, 610 pairs of cells | 1568–3528 | 1287 s |
| Finite arrays | 100 with L = 5 and 100 with L = 7 | 28 800–64 800 and 56 448–127 008 | 111 s and 285 s; longest 14 s |
| Finite elements | 102 runs on 50 surfaces | 0.19–2.77 million degrees of freedom | 24 604 s in total |
| Finite elements  first group | 24 surfaces | 0.41–1.14 million degrees of freedom | 1 732 s in total |
| Second code | 10 pairs of stripe surfaces, 4 checkerboards and 8 cells with circular patches, 12 checkerboards at oblique incidence with two spectral sums | up to 4320 (circular patches) | 11906 s in total, longest 2110 s |
