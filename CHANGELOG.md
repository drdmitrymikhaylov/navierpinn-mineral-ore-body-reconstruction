# Changelog

## 2026-12-14

- The free-surface condition, run (computed 2026-12-11): the README configuration for
  25 seeds under four problem statements — the shipped one (reproduces
  `offset_check.json` to the digit), a traction-free top face, top face plus rollers on
  the sides, top face plus free sides. With σ·n = 0 on the top face the top compression
  goes 0.77 → −0.005, the gradient of σ_zz 0.82 → 0.98, the top displacement −1.00 →
  −0.422 against the column's −0.417 (23 of 25 seeds within 3 %). The shear on the lateral
  faces is now read directly: in the shipped statement the sides carry S̄ = 0.173 ± 0.028
  of the weight against a gradient shortfall of 0.176, and the interior residual averages
  −0.0025 — the 10-21 "either the faces carry 12–21 % in shear or the interior equation
  is not met" resolves to the first. Rollers give the closed-form column to 0.024 in
  σ_zz; free sides at this budget trade the interior (f̄_z −0.034) for the faces. ρ(PDE
  loss, offset) = −0.70 in the shipped statement; with the top free ρ(loss, |offset|) =
  +0.58 and ρ(loss, u_z error) = −0.14. New README section "The free surface, imposed",
  three sentences of the two earlier sections qualified in place,
  `results/free_surface_check.json` (100 runs), `tests/test_free_surface.py` (10 tests).
  The condition is an option in the private solver, not the default.

## 2026-10-21

- The lithostatic column again, for 25 seeds (seeds 0–4 reproduce the September runs to
  every stored digit). The top-face compression is there in 25 of 25 seeds, 0.77 ± 0.21
  (0.23 to 1.01); the network's own top displacement follows from its fitted stress
  profile as a laterally confined column within 2.4 % ± 1.7, so the "overburden"
  reading is mechanical, not a name. The gradient of σ_zz is 0.79 to 0.88 in every seed,
  never the 1.0 a column with traction-free sides needs. Confinement holds at the base
  (σ_xx / σ_zz 0.332 ± 0.001) and scatters at the top (0.21 ± 0.13), and the three seeds
  with the smallest offset are the three least confined — correction: seed 4, "within 4 %
  at the base", has the top stress state furthest from the column. The final loss
  correlates with the error at Spearman ρ = −0.69 / −0.72: the loss ranks the runs
  backwards. New README section, `results/offset_check.json`,
  `tests/test_offset_check.py` (8 tests).

## 2026-10-19

- LICENSE now holds the standard CC BY 4.0 legal text, so GitHub recognises the licence (it showed "Other" before). The terms are unchanged; the note on what each licence covers moved to `NOTICE.md`.

## 2026-09-28

- Checked the solver against the lithostatic column (runs made 2026-09-24, committed today), the one default case with a
  closed form. Five seeds at the README configuration: the top face carries a
  compression of −0.75 ± 0.32 where a free surface should read 0, top displacement
  −0.98 ± 0.26 against −0.417, and the seed with the smallest loss is the worst.
  Cause: no traction condition on the free surface, so the stress level is
  undetermined. New README section, `results/lithostatic_check.json`,
  `tests/test_readme_numbers.py` (8 tests).
