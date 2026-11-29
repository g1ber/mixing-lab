"""
test_physics.py — verification for physics.py (Phase 1 transfer line).

Checks closed forms, conservation, limiting cases, the Mooney diagnostic,
and reproduces the sizing table quoted to the user on 2026-11-28.
Run: .venv/bin/python test_physics.py
"""

import numpy as np
import physics as ph

FAILURES = []


def check(name, value, expected, tol, mode="rel"):
    if mode == "rel":
        err = abs(value - expected) / max(abs(expected), 1e-30)
    else:
        err = abs(value - expected)
    ok = err <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:<62s} got {value:.6g}  "
          f"expected {expected:.6g}  err {err:.2e} (tol {tol:.0e})")
    if not ok:
        FAILURES.append(name)


R = 0.075          # 6-inch pipe radius (m)
L = 15.0           # total line length (m)
rho = 1050.0
Q_DESIGN = 330 * 3.785411784 / 1000.0 / 30.0   # 330 gal in 30 s -> m^3/s
NO_SLIP = {"model": "none"}

print("=" * 100)
print("1. Newtonian: profile, conservation, f = 64/Re")
rheo = {"model": "newtonian", "mu": 1.0}
sol = ph.pipe_solution(Q_DESIGN, R, L, rheo, NO_SLIP)
check("profile integral = Q (conservation)", sol["Q_check"], Q_DESIGN, 2e-3)
U = Q_DESIGN / (np.pi * R**2)
u_exact = 2 * U * (1 - (sol["r"] / R) ** 2)
check("u(r) vs analytic parabola (max abs err, rel to U)",
      np.max(np.abs(sol["u"] - u_exact)) / U, 0.0, 2e-3, mode="abs")
Re = ph.generalized_Re(Q_DESIGN, R, rho, rheo, sol["gamma_w"])
f = 2 * sol["G"] * 2 * R / (rho * U**2)
check("f vs 64/Re", f, 64.0 / Re, 1e-9)

print("=" * 100)
print("2. Newtonian slip: enhancement 1 + 4b/R, b->0 recovery, plug limit")
for b_over_R in (0.05, 0.1, 0.25):
    slip = {"model": "navier", "b": b_over_R * R}
    enh = ph.enhancement_factor(sol["G"], R, rheo, slip)
    check(f"enhancement b/R={b_over_R}", enh, 1 + 4 * b_over_R, 1e-9)
check("b=0 recovers no-slip",
      ph.Q_of_G(sol["G"], R, rheo, {"model": "navier", "b": 0.0}),
      ph.Q_of_G(sol["G"], R, rheo, NO_SLIP), 1e-12)
dp_small_b = ph.solve_G_for_Q(Q_DESIGN, R, rheo, {"model": "navier", "b": 0.01 * R}) * L
dp_big_b = ph.solve_G_for_Q(Q_DESIGN, R, rheo, {"model": "navier", "b": 50.0 * R}) * L
check("plug limit: dp(b=50R) << dp(b=0.01R) at fixed Q",
      dp_big_b / dp_small_b, 0.0, 0.05, mode="abs")

print("=" * 100)
print("3. Power-law: profile, enhancement 1 + (b/R)(3n+1)/n, n=1 recovery")
rheo_pl = {"model": "powerlaw", "K": 3.16, "n": 0.5}
sol_pl = ph.pipe_solution(Q_DESIGN, R, L, rheo_pl, NO_SLIP)
check("power-law profile integral = Q", sol_pl["Q_check"], Q_DESIGN, 2e-3)
n = 0.5
u_pl_exact = (n / (n + 1)) * sol_pl["gamma_w"] * R * (1 - (sol_pl["r"] / R) ** ((n + 1) / n))
check("power-law u(r) vs analytic (max abs err, rel to U)",
      np.max(np.abs(sol_pl["u"] - u_pl_exact)) / sol_pl["U"], 0.0, 3e-3, mode="abs")
enh_pl = ph.enhancement_factor(sol_pl["G"], R, rheo_pl, {"model": "navier", "b": 0.1 * R})
check("power-law enhancement b/R=0.1", enh_pl, 1 + 0.1 * (3 * n + 1) / n, 1e-9)
check("power-law n=1,K=mu recovers Newtonian",
      ph.Q_of_G(3000.0, R, {"model": "powerlaw", "K": 1.0, "n": 1.0}, NO_SLIP),
      ph.Q_of_G(3000.0, R, {"model": "newtonian", "mu": 1.0}, NO_SLIP), 1e-12)

print("=" * 100)
print("4. Bingham: Buckingham-Reiner, start-up pressure, tau_y->0 recovery")
rheo_b = {"model": "bingham", "tau_y": 20.0, "mu_p": 0.8}
sol_b = ph.pipe_solution(Q_DESIGN, R, L, rheo_b, NO_SLIP)
check("Bingham profile integral = Q", sol_b["Q_check"], Q_DESIGN, 5e-3)
G_y = 2 * rheo_b["tau_y"] / R
check("Q = 0 below start-up (no slip)", ph.Q_of_G(0.9 * G_y, R, rheo_b, NO_SLIP), 0.0, 0.0, mode="abs")
check("start-up dp_y = 4 L tau_y / D", G_y * L, 4 * L * rheo_b["tau_y"] / (2 * R), 1e-12)
check("Bingham tau_y->0 recovers Newtonian(mu_p)",
      ph.Q_of_G(3000.0, R, {"model": "bingham", "tau_y": 1e-9, "mu_p": 0.8}, NO_SLIP),
      ph.Q_of_G(3000.0, R, {"model": "newtonian", "mu": 0.8}, NO_SLIP), 1e-6)
# plug: velocity flat inside r_p = R * tau_y/tau_w
r_p = R * rheo_b["tau_y"] / sol_b["tau_w"]
inside = sol_b["r"] < 0.9 * r_p
check("plug region flat (max-min)/U", (sol_b["u"][inside].max() - sol_b["u"][inside].min()) / sol_b["U"],
      0.0, 1e-9, mode="abs")

print("=" * 100)
print("5. Carreau: Newton-solve residual, Newtonian recovery, conservation")
rheo_c = {"model": "carreau", "mu0": 5.0, "muinf": 0.05, "lam": 0.5, "n": 0.4}
tau_test = np.array([1.0, 50.0, 500.0])
gam_test = ph.shear_rate(tau_test, rheo_c)
tau_back = ph.carreau_mu(gam_test, 5.0, 0.05, 0.5, 0.4) * gam_test
check("Carreau tau(gamma(tau)) = tau (max rel err)",
      np.max(np.abs(tau_back - tau_test) / tau_test), 0.0, 1e-8, mode="abs")
check("Carreau mu0=muinf recovers Newtonian",
      ph.Q_of_G(3000.0, R, {"model": "carreau", "mu0": 1.0, "muinf": 1.0, "lam": 0.5, "n": 0.4}, NO_SLIP),
      ph.Q_of_G(3000.0, R, {"model": "newtonian", "mu": 1.0}, NO_SLIP), 2e-3)
sol_c = ph.pipe_solution(Q_DESIGN, R, L, rheo_c, NO_SLIP)
check("Carreau profile integral = Q", sol_c["Q_check"], Q_DESIGN, 3e-3)

print("=" * 100)
print("6. Mooney diagnostic: linearity, extracted u_s, Newtonian intercept = gamma_w")
slip_nav = {"model": "navier", "b": 0.005}
curves = ph.mooney_curves({"model": "newtonian", "mu": 1.0}, slip_nav,
                          tau_w_list=[100.0, 300.0],
                          R_list=[0.025, 0.05, 0.075, 0.1])
for c in curves:
    # R^2 of the linear fit
    pred = c["slope"] * c["invR"] + c["intercept"]
    ss_res = np.sum((c["gamma_a"] - pred) ** 2)
    ss_tot = np.sum((c["gamma_a"] - c["gamma_a"].mean()) ** 2)
    check(f"Mooney linearity R^2 (tau_w={c['tau_w']:.0f})", 1 - ss_res / ss_tot, 1.0, 1e-9, mode="abs")
    check(f"Mooney extracted u_s (tau_w={c['tau_w']:.0f})", c["u_s_extracted"], c["u_s_true"], 1e-9)
    check(f"Mooney intercept = gamma_w (tau_w={c['tau_w']:.0f})", c["intercept"], c["gamma_w_true"], 1e-9)
# Mooney stress-dependent slip: no slip below tau_s
slip_m = {"model": "mooney", "tau_s": 150.0, "beta": 1e-4}
check("Mooney slip = 0 below tau_s", ph.slip_velocity(100.0, 100.0, slip_m), 0.0, 0.0, mode="abs")
check("Mooney slip above tau_s", ph.slip_velocity(250.0, 250.0, slip_m), 1e-4 * 100.0, 1e-12)

print("=" * 100)
print("7. Sizing table reproduction (2026-11-28): Newtonian mu=1 Pa.s, Q=41.6 L/s, L=15 m")
for D_mm, dp_fric_exp, Re_exp in ((100, 254e3, 557), (150, 50.3e3, 371), (200, 15.9e3, 278)):
    sol_t = ph.pipe_solution(Q_DESIGN, D_mm / 2000.0, L, {"model": "newtonian", "mu": 1.0}, NO_SLIP)
    Re_t = ph.generalized_Re(Q_DESIGN, D_mm / 2000.0, rho, {"model": "newtonian", "mu": 1.0}, sol_t["gamma_w"])
    check(f"D={D_mm} mm friction dp (Pa)", sol_t["dp"], dp_fric_exp, 0.01)
    check(f"D={D_mm} mm Re", Re_t, Re_exp, 0.01)
check("static head 9.14 m (Pa)", rho * ph.G_GRAV * 9.144, 94.1e3, 0.005)

print("=" * 100)
print("8. Operating point + batch (default case)")
cfg = {
    "rho": rho, "rheo": {"model": "newtonian", "mu": 1.0}, "slip": NO_SLIP,
    "R_pipe": 0.075, "L_riser": 9.14, "L_horiz": 6.0, "H_lift": 9.14 - 1.04,
    "d_nozzle": 0.10, "Cd_nozzle": 0.85, "submerged_depth": 0.0,
    "K_minors": 2.3, "eps_pipe": 4.5e-5, "filter": None,
    "tank_base_elev": 0.0,
}
pump = {"type": "pd", "N_rps": 10.0, "V_rev": 4.5e-3, "C_slip": 1.4e-8, "eta": 0.7}
op = ph.operating_point(cfg, pump)
mu_app = op["mu_app"]
resid = ph.pump_dp(op["Q"], pump, rho, mu_app) - op["dp"]
check("operating point residual (Pa)", resid, 0.0, 1.0, mode="abs")
check("Q_op near displacement flow (rel)", op["Q"] / (pump["N_rps"] * pump["V_rev"]), 1.0, 0.15)
V_tote = 330 * 3.785411784 / 1000.0
A_tote, A_tank, V_heel = 1.2, np.pi * 1.67**2 / 4, 7.77
bt = ph.batch_transfer(cfg, pump, V_tote, A_tote, A_tank, V_heel, nozzle_elev=9.14, n_steps=10)
check("batch completes", 1.0 if bt["completed"] else 0.0, 1.0, 0.0, mode="abs")
check("transfer time ~ V/Q_op (s)", bt["t_total"], V_tote / op["Q"], 0.05)
print(f"      default case: Q_op = {op['Q']*1000:.1f} L/s, dp = {op['dp']/1000:.0f} kPa, "
      f"P_shaft = {op['P_shaft']/1000:.1f} kW, transfer = {bt['t_total']:.0f} s, "
      f"regime = {op['system']['regime']}, Re = {op['system']['sol']['Re']:.0f}")

print("=" * 100)
print("9. Turbulent fallback: water, Blasius + Prandtl-Karman checks, slip reduces dp")
# Blasius is only valid for Re <~ 1e5; test there, and test Haaland against
# the Prandtl-Karman smooth-pipe law at high Re.
Q_w = 0.00589  # -> U ~ 0.333 m/s, Re ~ 5e4
dp_t, f_t = ph.turbulent_dp_newtonian(Q_w, 0.075, 15.0, 1000.0, 1e-3, 0.0)
Re_w = 1000.0 * (Q_w / (np.pi * 0.075**2)) * 0.15 / 1e-3
check("turbulent f vs Blasius at Re~5e4 (smooth)", f_t, 0.316 * Re_w**-0.25, 0.03)
Q_w2 = 0.05  # -> Re ~ 4.2e5
_, f_t2 = ph.turbulent_dp_newtonian(Q_w2, 0.075, 15.0, 1000.0, 1e-3, 0.0)
Re_w2 = 1000.0 * (Q_w2 / (np.pi * 0.075**2)) * 0.15 / 1e-3
f_pk = 0.013
for _ in range(100):  # Prandtl-Karman: 1/sqrt(f) = -2 log10(2.51/(Re sqrt(f)))
    f_pk = (-2.0 * np.log10(2.51 / (Re_w2 * np.sqrt(f_pk)))) ** -2
check("turbulent f vs Prandtl-Karman at Re~4.2e5", f_t2, f_pk, 0.01)
dp_t, _ = ph.turbulent_dp_newtonian(Q_w2, 0.075, 15.0, 1000.0, 1e-3, 0.0)
dp_ts, _ = ph.turbulent_dp_newtonian(Q_w2, 0.075, 15.0, 1000.0, 1e-3, 0.0, b_slip=5e-4)
check("turbulent slip reduces dp (ratio < 1)", dp_ts / dp_t, 0.0, 0.99, mode="abs")

print("=" * 100)
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S): {FAILURES}")
    raise SystemExit(1)
print("ALL CHECKS PASSED")
