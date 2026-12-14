"""Pin the numbers in README 'The free surface, imposed' to
results/free_surface_check.json (25 seeds at the README configuration under
four problem statements; the baseline runs are those of
results/offset_check.json, reproduced).

Run: python3 -m pytest tests/
"""

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "results" / "free_surface_check.json").read_text())
OFFSET = json.loads((ROOT / "results" / "offset_check.json").read_text())
README = " ".join((ROOT / "README.md").read_text().split())
V = DATA["variants"]
RUNS = DATA["runs"]
VARIANTS = ["baseline", "top_free", "top_rollers", "top_sides_free"]
LABEL = {"baseline": "fixed base only (shipped)", "top_free": "+ free top face",
         "top_rollers": "+ free top, rollers on the sides",
         "top_sides_free": "+ free top, free sides"}
UZ_TOP = -1 / 2.4
Z = [0.0, 0.25, 0.5, 0.75, 1.0]


def mean_sd(values, ddof=1):
    n = len(values)
    m = sum(values) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - ddof))
    return m, sd


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for rank, i in enumerate(order, 1):
            r[i] = rank
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy)


def neg(s):
    return s.replace("-", "−")


def fmt(m, sd, nd=2):
    return neg(f"{m:.{nd}f} ± {sd:.{nd}f}")


def rng(values, nd=2):
    return neg(f"({min(values):.{nd}f} to {max(values):.{nd}f})")


def cf3(v):
    """A closed-form value to three decimals; an exact zero prints as 0.000."""
    return "0.000" if abs(v) < 5e-4 else neg(f"{v:.3f}")


def col(variant, key):
    return [r[key] for r in RUNS[variant]]


def variant_rows():
    """Rows of the four-statement table, as printed in the README."""
    rows = []
    for v in VARIANTS:
        off = col(v, "offset_top")
        grad = col(v, "szz_gradient")
        base = [r["levels"][0]["szz_mean"] for r in RUNS[v]]
        uz = col(v, "uz_top")
        S = col(v, "S_mean")
        loss = col(v, "final_loss")
        rows.append(
            f"| {LABEL[v]} | {fmt(*mean_sd(off), 3)} {rng(off, 3)} | {fmt(*mean_sd(grad), 3)} {rng(grad, 3)} | "
            f"{fmt(*mean_sd(base), 3)} | {fmt(*mean_sd(uz), 3)} {rng(uz, 3)} | "
            f"{fmt(*mean_sd(S), 3)} | {min(loss):.1e} to {max(loss):.1e} |"
        )
    return rows


def balance_rows():
    """Fitted gradient against the face shear and the interior residual."""
    rows = []
    for v in VARIANTS:
        grad = col(v, "szz_gradient")
        S = col(v, "S_mean")
        fz = [r["residual"]["fz_mean"] for r in RUNS[v]]
        pred = col(v, "balance_predicted_gradient")
        bal = [abs(r["balance_residual"]) for r in RUNS[v]]
        rows.append(
            f"| {LABEL[v]} | {fmt(*mean_sd(grad), 3)} | {fmt(*mean_sd(S), 3)} | "
            f"{fmt(*mean_sd(fz), 3)} | {fmt(*mean_sd(pred), 3)} | {max(bal):.3f} |"
        )
    return rows


def column_rows():
    """Rollers variant against the closed form, level by level."""
    rows = []
    for zi, z in enumerate(Z):
        szz = [r["levels"][zi]["szz_mean"] for r in RUNS["top_rollers"]]
        uz = [r["levels"][zi]["uz_mean"] for r in RUNS["top_rollers"]]
        vm = [r["levels"][zi]["vm_mean"] for r in RUNS["top_rollers"]]
        rows.append(
            f"| {z:g} | {fmt(*mean_sd(szz), 3)} | {cf3(-(1 - z))} | "
            f"{fmt(*mean_sd(uz), 3)} | {cf3(-(z - z * z / 2) / 1.2)} | "
            f"{fmt(*mean_sd(vm), 3)} | {cf3(2 / 3 * (1 - z))} |"
        )
    return rows


def stats(variant, key):
    m, sd = mean_sd(col(variant, key))
    vals = col(variant, key)
    return m, sd, min(vals), max(vals)


def count_within(variant, key, target, tol, relative=False):
    n = 0
    for v in col(variant, key):
        err = abs(v - target) / abs(target) if relative else abs(v - target)
        n += err <= tol
    return n


def worst_rel(variant, key, target):
    runs = RUNS[variant]
    r = max(runs, key=lambda r: abs(r[key] - target))
    return r["seed"], (r[key] - target) / abs(target)


# ---------------------------------------------------------------- tests

def test_baseline_is_offset_check_to_the_digit():
    base = {r["seed"]: r for r in RUNS["baseline"]}
    old = {r["seed"]: r for r in OFFSET["runs"]}
    assert sorted(base) == sorted(old) == list(range(25))
    for s in base:
        assert base[s]["final_loss"] == old[s]["final_loss"]
        assert base[s]["offset_top"] == old[s]["offset_top"]
        assert base[s]["szz_gradient"] == old[s]["szz_gradient"]
        for a, b in zip(base[s]["levels"], old[s]["levels"]):
            assert a["szz_mean"] == b["szz_mean"] and a["uz_mean"] == b["uz_mean"]
    for v in VARIANTS:
        assert len(RUNS[v]) == 25 and V[v]["n_seeds"] == 25


def test_summaries_match_runs():
    for v in VARIANTS:
        for key in ("offset_top", "szz_gradient", "uz_top", "S_mean", "final_loss"):
            m, sd = mean_sd(col(v, key))
            assert abs(V[v][key]["mean"] - m) < 1e-12
            assert abs(V[v][key]["sd"] - sd) < 1e-12
        assert V[v]["n_offset_compressive"] == sum(o > 0 for o in col(v, "offset_top"))


def test_vertical_balance_closes():
    """d<szz>/dz = 1 - S - f_z: the fitted gradient against the directly read
    face shear and interior residual, seed by seed."""
    for v in ("baseline", "top_free", "top_rollers"):
        for r in RUNS[v]:
            pred = 1.0 - r["S_mean"] - r["residual"]["fz_mean"]
            assert abs(r["balance_predicted_gradient"] - pred) < 1e-12
            assert abs(r["balance_residual"] - (r["szz_gradient"] - pred)) < 1e-12
            assert abs(r["balance_residual"]) <= 0.024
    base_resid = [abs(r["balance_residual"]) for r in RUNS["baseline"]]
    assert max(base_resid) <= 0.012
    S, _ = mean_sd(col("baseline", "S_mean"))
    b, _ = mean_sd(col("baseline", "szz_gradient"))
    assert round(S, 3) == 0.173 and round(1 - b, 3) == 0.176
    # the free-sides block is where the interior equation gives way
    fz = [r["residual"]["fz_mean"] for r in RUNS["top_sides_free"]]
    assert max(fz) < -0.025 and min(fz) > -0.045
    assert max(r["balance_residual"] for r in RUNS["top_sides_free"]) < -0.05


def test_free_top_removes_the_offset():
    m, sd, lo, hi = stats("top_free", "offset_top")
    assert round(m, 3) == -0.005 and round(sd, 3) == 0.006
    assert round(lo, 3) == -0.021 and round(hi, 3) == 0.003
    assert V["top_free"]["n_offset_compressive"] == 5
    assert count_within("top_free", "offset_top", 0.0, 0.01) == 22
    g = stats("top_free", "szz_gradient")
    assert round(g[0], 2) == 0.98 and round(g[2], 3) == 0.963 and round(g[3], 3) == 0.995
    u = stats("top_free", "uz_top")
    assert round(u[0], 3) == -0.422 and round(u[1], 3) == 0.008
    assert count_within("top_free", "uz_top", UZ_TOP, 0.03, relative=True) == 23
    seed, rel = worst_rel("top_free", "uz_top", UZ_TOP)
    assert seed == 19 and round(100 * rel) == -8  # 7.9 % over the column
    assert round(V["top_free"]["szz_base"]["mean"], 2) == -0.98
    assert round(V["top_free"]["vm_base"]["mean"], 3) == 0.655
    assert round(V["baseline"]["vm_base"]["mean"], 2) == 1.07
    # the top face, once imposed, carries no shear
    for v, bound in (("baseline", 0.03), ("top_free", 0.003)):
        sxz = [r["top_face"]["abs_sxz_mean"] for r in RUNS[v]]
        syz = [r["top_face"]["abs_syz_mean"] for r in RUNS[v]]
        if v == "baseline":
            assert mean_sd(sxz)[0] > bound and mean_sd(syz)[0] > bound
        else:
            assert mean_sd(sxz)[0] < bound and mean_sd(syz)[0] < bound


def test_rollers_against_the_closed_form():
    cf = [r["closed_form"] for r in RUNS["top_rollers"]]
    for key, mean_r, max_r in (("szz_max_abs_err", 0.024, 0.073),
                               ("uz_max_abs_err", 0.012, 0.034),
                               ("vm_max_abs_err", 0.022, 0.049)):
        vals = [c[key] for c in cf]
        assert round(mean_sd(vals)[0], 3) == mean_r and round(max(vals), 3) == max_r
    share = [max(r["ux_abs_mean_max"], r["uy_abs_mean_max"]) / abs(r["uz_top"])
             for r in RUNS["top_rollers"]]
    assert 0.003 < min(share) and max(share) < 0.017
    u = stats("top_rollers", "uz_top")
    assert round(u[0], 3) == -0.407 and count_within("top_rollers", "uz_top", UZ_TOP, 0.03, True) == 16
    seed, rel = worst_rel("top_rollers", "uz_top", UZ_TOP)
    assert seed == 23 and round(100 * rel, 1) == 8.1
    assert round(V["top_rollers"]["sxx_over_szz_base"]["mean"], 3) == 0.340


def test_shear_read_directly():
    """The baseline's short gradient is lateral shear, read on the faces."""
    S_lvl = [x["mean"] for x in V["baseline"]["S_by_level"]]
    assert [round(s, 3) for s in S_lvl] == [0.150, 0.171, 0.182, 0.184, 0.180]
    side = V["baseline"]["abs_side_shear_mean"]
    assert round(side["mean"], 3) == 0.051 and round(side["sd"], 3) == 0.014
    sxz = mean_sd([r["top_face"]["abs_sxz_mean"] for r in RUNS["baseline"]])[0]
    syz = mean_sd([r["top_face"]["abs_syz_mean"] for r in RUNS["baseline"]])[0]
    assert round(sxz, 3) == 0.038 and round(syz, 3) == 0.039
    fz = mean_sd([r["residual"]["fz_mean"] for r in RUNS["baseline"]])
    assert round(fz[0], 4) == -0.0025
    assert round(V["top_free"]["S_mean"]["mean"], 3) == 0.015
    assert round(1 - V["top_free"]["szz_gradient"]["mean"], 3) == 0.017
    sxx_top = [r["levels"][4]["sxx_mean"] for r in RUNS["top_free"]]
    assert round(min(sxx_top), 3) == 0.017 and round(max(sxx_top), 3) == 0.074


def test_free_sides_trade_the_interior():
    g = stats("top_sides_free", "szz_gradient")
    assert round(g[0], 3) == 0.939 and round(g[1], 3) == 0.004
    u = col("top_sides_free", "uz_top")
    over = [(x - UZ_TOP) / UZ_TOP for x in u]  # positive = larger than the column
    assert round(100 * min(over)) == 5 and round(100 * max(over)) == 15
    fz = [r["residual"]["fz_mean"] for r in RUNS["top_sides_free"]]
    assert round(mean_sd(fz)[0], 3) == -0.034 and round(min(fz), 3) == -0.041 and round(max(fz), 3) == -0.026
    bal = stats("top_sides_free", "balance_residual")
    assert round(bal[0], 3) == -0.064 and round(bal[2], 3) == -0.077 and round(bal[3], 3) == -0.050
    loss = stats("top_sides_free", "final_loss")
    assert round(loss[2], 3) == 0.030 and round(loss[3], 3) == 0.050
    assert round(V["top_sides_free"]["final_pde_loss"]["mean"], 4) == 0.0039
    assert round(V["top_sides_free"]["vm_base"]["mean"], 2) == 0.88


def test_loss_sees_the_error_partly():
    sp = pytest.importorskip("scipy.stats")
    for v, key, rho in (("baseline", "spearman_loss_vs_offset", -0.69),
                        ("baseline", "spearman_pde_loss_vs_offset", -0.70),
                        ("top_free", "spearman_loss_vs_abs_offset", 0.58),
                        ("top_free", "spearman_loss_vs_uz_err", -0.14),
                        ("top_rollers", "spearman_loss_vs_uz_err", 0.45),
                        ("top_rollers", "spearman_loss_vs_offset", -0.20)):
        assert round(V[v][key]["rho"], 2) == rho
    loss = col("top_free", "final_loss")
    off = [abs(o) for o in col("top_free", "offset_top")]
    assert round(spearman(loss, off), 2) == 0.58
    r, p = sp.spearmanr(loss, off)
    assert round(p, 3) == round(V["top_free"]["spearman_loss_vs_abs_offset"]["p"], 3) == 0.002
    assert round(V["top_free"]["spearman_loss_vs_uz_err"]["p"], 1) == 0.5
    assert round(V["top_rollers"]["spearman_loss_vs_uz_err"]["p"], 3) == 0.025


def test_readme_tables_and_prose():
    for row in variant_rows() + balance_rows() + column_rows():
        assert row in README, row
    for anchor in ANCHORS:
        assert anchor in README, anchor


def test_prose_derived_numbers():
    uz_free = V["top_free"]["uz_top"]["mean"]
    uz_roll = V["top_rollers"]["uz_top"]["mean"]
    assert round(100 * (uz_free - UZ_TOP) / UZ_TOP, 1) == 1.3   # over the column
    assert round(100 * (UZ_TOP - uz_roll) / UZ_TOP, 1) == 2.4   # short of it
    assert round(V["baseline"]["uz_top"]["sd"], 2) == 0.17
    assert round(V["top_free"]["uz_top"]["sd"], 3) == 0.008
    fz = mean_sd([r["residual"]["fz_mean"] for r in RUNS["baseline"]])[0]
    assert round(100 * abs(fz), 2) == 0.25
    cf = [r["closed_form"] for r in RUNS["top_free"]]
    for key, m, sd, lo, hi in (("szz_max_abs_err", 0.023, 0.009, 0.010, 0.047),
                               ("uz_max_abs_err", 0.009, 0.006, 0.003, 0.034),
                               ("vm_max_abs_err", 0.050, 0.012, None, None)):
        vals = [c[key] for c in cf]
        assert round(mean_sd(vals)[0], 3) == m and round(mean_sd(vals)[1], 3) == sd
        if lo is not None:
            assert round(min(vals), 3) == lo and round(max(vals), 3) == hi
    for v, lo, hi in (("baseline", 0.7, 3.6), ("top_free", 1.0, 5.3), ("top_rollers", 1.4, 12.9)):
        loss = col(v, "final_loss")
        assert round(1e3 * min(loss), 1) == lo and round(1e3 * max(loss), 1) == hi
    assert round(1e3 * V["top_free"]["final_pde_loss"]["mean"], 1) == 2.4
    assert round(1e3 * V["baseline"]["final_pde_loss"]["mean"], 1) == 1.5
    for v, lo, hi in (("baseline", 1, 36), ("top_free", 2, 21)):
        s = V[v]["lateral_disp_share"]
        assert round(100 * s["min"]) == lo and round(100 * s["max"]) == hi
    assert round(V["top_rollers"]["sxx_over_szz_base"]["sd"], 3) == 0.003


ANCHORS = [
    "0.77 → −0.005",
    "0.82 → 0.98",
    "−1.59 → −0.98",
    "1.07 → 0.655",
    "−1.00 → −0.422",
    "S̄ = 0.173 ± 0.028 (0.119 to 0.213",
    "1 − b = 0.176",
    "f̄_z of −0.0025 ± 0.0024",
    "0.011 or better in every seed",
    "22 of 25 within 0.01",
    "23 of 25 within 3 %",
    "seed 19, 7.9 % over",
    "16 of 25 within 3 %",
    "seed 23, 8.1 % short",
    "1.3 % over",
    "2.4 % short",
    "from 0.17 to 0.008",
    "0.023 ± 0.009 in σ_zz (0.010 to 0.047",
    "0.009 ± 0.006 in u_z (0.003 to 0.034)",
    "0.050 ± 0.012 in von Mises",
    "0.150 at the base to 0.184 at z = 0.75",
    "0.051 ± 0.014",
    "0.038 / 0.039",
    "0.25 % of the body force",
    "(S̄ = 0.015)",
    "0.017 to 0.074",
    "0.4 to 1.6 % of the vertical",
    "2 to 21 %",
    "σ_xx / σ_zz at the base 0.340 ± 0.003",
    "0.939 ± 0.004",
    "−0.457 ± 0.009",
    "5 to 15 % more than the column",
    "−0.034 ± 0.004 (−0.041 to −0.026)",
    "−0.064 ± 0.007 (−0.077 to −0.050)",
    "3.0 to 5.0 × 10⁻²",
    "3.9 × 10⁻³",
    "= +0.58 (p = 0.002)",
    "ρ = −0.14 (p = 0.50)",
    "= +0.45 (p = 0.025)",
    "(ρ = −0.20, p = 0.33)",
    "−0.70 (p = 1.1 × 10⁻⁴)",
    "1.0 to 5.3 × 10⁻³",
    "2.4 against 1.5 × 10⁻³",
    "1.4 to 12.9 × 10⁻³",
]


if __name__ == "__main__":
    print("\n".join(variant_rows())); print()
    print("\n".join(balance_rows())); print()
    print("\n".join(column_rows())); print()
    for v in VARIANTS:
        print("==", v)
        for key in ("offset_top", "szz_gradient", "uz_top", "S_mean", "final_loss",
                    "final_pde_loss", "lateral_disp_share", "balance_residual"):
            s = V[v][key]
            print(f"  {key}: {s['mean']:.4f} ± {s['sd']:.4f} ({s['min']:.4f} to {s['max']:.4f})")
        print("  compressive", V[v]["n_offset_compressive"],
              "within0.01", count_within(v, "offset_top", 0.0, 0.01),
              "uz within3%", count_within(v, "uz_top", UZ_TOP, 0.03, True),
              "worst", worst_rel(v, "uz_top", UZ_TOP))
        print("  szz_base", V[v]["szz_base"]["mean"], "vm_base", V[v]["vm_base"]["mean"],
              "sxx/szz base", V[v]["sxx_over_szz_base"]["mean"])
        fz = [r["residual"]["fz_mean"] for r in RUNS[v]]
        print("  fz_mean", mean_sd(fz), min(fz), max(fz))
        print("  top face sxz/syz", mean_sd([r["top_face"]["abs_sxz_mean"] for r in RUNS[v]])[0],
              mean_sd([r["top_face"]["abs_syz_mean"] for r in RUNS[v]])[0],
              "side |shear|", V[v]["abs_side_shear_mean"]["mean"], V[v]["abs_side_shear_mean"]["sd"])
        print("  S by level", [round(x["mean"], 3) for x in V[v]["S_by_level"]])
        print("  sxx top", min(r["levels"][4]["sxx_mean"] for r in RUNS[v]),
              max(r["levels"][4]["sxx_mean"] for r in RUNS[v]))
        cf = [r["closed_form"] for r in RUNS[v]]
        for key in ("szz_max_abs_err", "uz_max_abs_err", "vm_max_abs_err"):
            vals = [c[key] for c in cf]
            print(f"  {key}: {mean_sd(vals)[0]:.4f} ± {mean_sd(vals)[1]:.4f} max {max(vals):.4f} min {min(vals):.4f}")
        share = [max(r["ux_abs_mean_max"], r["uy_abs_mean_max"]) / abs(r["uz_top"]) for r in RUNS[v]]
        print("  lateral share", min(share), max(share))
        for key in [k for k in V[v] if k.startswith("spearman")]:
            print("  ", key, V[v][key])
        print("  side loss", [round(r["final_side_loss"], 5) for r in RUNS[v]][:5],
              "pde", V[v]["final_pde_loss"]["mean"], "secs", V[v]["seconds_total"])
