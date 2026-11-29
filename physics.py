"""
physics.py — Phase 1 transfer-line physics for the 3D Mixing Lab.

Process: tote -> pump -> riser -> horizontal run -> nozzle -> stirred tank.

Everything is SI internally. The pipe model is the classical one:
  * shell balance gives tau(r) = r*G/2  (G = dp/L) for ANY fluid;
  * the constitutive law gives gamma_dot(tau), integrated via the
    Rabinowitsch-Mooney integral Q = pi * int_0^R r^2 gamma_dot dr + pi R^2 u_s;
  * wall slip enters only through u_s (Navier: u_s = b*gamma_w;
    Mooney: u_s = beta*max(0, tau_w - tau_s)).
Closed forms are used where they exist (Newtonian, power-law, Bingham);
Carreau is integrated numerically. Turbulent fallbacks: Colebrook (Newtonian,
with a log-law slip shift) and Dodge-Metzner (power-law).
"""

import numpy as np

# np.trapezoid is numpy>=2.0; np.trapz is the pre-2.0 name for the same call.
_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

G_GRAV = 9.80665
KAPPA = 0.41  # von Karman constant
B_LOG = 5.0   # log-law intercept


# ----------------------------------------------------------------------------
# Rheology
# ----------------------------------------------------------------------------

def carreau_mu(gamma, mu0, muinf, lam, n):
    return muinf + (mu0 - muinf) * (1.0 + (lam * gamma) ** 2) ** ((n - 1.0) / 2.0)


def shear_rate(tau, rheo):
    """gamma_dot(tau) for each rheology. tau may be an array (Pa)."""
    tau = np.asarray(tau, dtype=float)
    model = rheo["model"]
    if model == "newtonian":
        return tau / rheo["mu"]
    if model == "powerlaw":
        return (np.maximum(tau, 0.0) / rheo["K"]) ** (1.0 / rheo["n"])
    if model == "bingham":
        return np.clip((tau - rheo["tau_y"]) / rheo["mu_p"], 0.0, None)
    if model == "carreau":
        mu0, muinf, lam, n = rheo["mu0"], rheo["muinf"], rheo["lam"], rheo["n"]
        g = np.maximum(tau, 0.0) / mu0  # initial guess
        for _ in range(60):
            mu = carreau_mu(g, mu0, muinf, lam, n)
            dmu = ((mu0 - muinf) * (n - 1.0) * lam**2 * g
                   * (1.0 + (lam * g) ** 2) ** ((n - 3.0) / 2.0))
            f = mu * g - tau
            df = mu + g * dmu
            step = f / np.where(df > 0, df, mu0)
            g = np.maximum(g - step, 0.0)
            if np.max(np.abs(step)) < 1e-13:
                break
        return g
    raise ValueError(f"unknown rheology model: {model}")


def apparent_viscosity(gamma, rheo):
    """mu_app = tau/gamma_dot at the given shear rate(s)."""
    gamma = np.maximum(np.asarray(gamma, dtype=float), 1e-12)
    model = rheo["model"]
    if model == "newtonian":
        return np.full_like(gamma, rheo["mu"], dtype=float)
    if model == "powerlaw":
        return rheo["K"] * gamma ** (rheo["n"] - 1.0)
    if model == "bingham":
        return rheo["tau_y"] / gamma + rheo["mu_p"]
    if model == "carreau":
        return carreau_mu(gamma, rheo["mu0"], rheo["muinf"], rheo["lam"], rheo["n"])
    raise ValueError(f"unknown rheology model: {model}")


def viscosity_for_pump(rheo, gamma_w):
    """Scalar apparent viscosity at the pipe wall shear rate (pump slip/derate)."""
    g = max(float(gamma_w), 1e-6)
    return float(apparent_viscosity(np.array([g]), rheo)[0])


# ----------------------------------------------------------------------------
# Wall slip
# ----------------------------------------------------------------------------

def slip_velocity(tau_w, gamma_w, slip):
    """u_s (m/s) at the wall."""
    model = slip["model"]
    if model == "none":
        return 0.0
    if model == "navier":
        return slip["b"] * gamma_w
    if model == "mooney":
        return slip["beta"] * max(0.0, tau_w - slip["tau_s"])
    raise ValueError(f"unknown slip model: {model}")


# ----------------------------------------------------------------------------
# Laminar pipe flow
# ----------------------------------------------------------------------------

def _Q_profile_numeric(G, R, rheo, nr=240):
    """pi * int_0^R r^2 gamma_dot(r) dr  (no slip contribution)."""
    r = np.linspace(0.0, R, nr)
    tau = r * G / 2.0
    gam = shear_rate(tau, rheo)
    return np.pi * _trapezoid(r**2 * gam, r)


def Q_of_G(G, R, rheo, slip):
    """Volumetric flow rate (m^3/s) at pressure gradient G = dp/L (Pa/m), laminar."""
    tau_w = R * G / 2.0
    model = rheo["model"]
    if model == "newtonian":
        gamma_w = tau_w / rheo["mu"]
        u_s = slip_velocity(tau_w, gamma_w, slip)
        return np.pi * R**4 * G / (8.0 * rheo["mu"]) + np.pi * R**2 * u_s
    if model == "powerlaw":
        gamma_w = (tau_w / rheo["K"]) ** (1.0 / rheo["n"]) if tau_w > 0 else 0.0
        u_s = slip_velocity(tau_w, gamma_w, slip)
        n = rheo["n"]
        return np.pi * R**3 * (n / (3.0 * n + 1.0)) * gamma_w + np.pi * R**2 * u_s
    if model == "bingham":
        tau_y, mu_p = rheo["tau_y"], rheo["mu_p"]
        gamma_w = max(0.0, (tau_w - tau_y) / mu_p)
        u_s = slip_velocity(tau_w, gamma_w, slip)
        if tau_w <= tau_y:
            return np.pi * R**2 * u_s  # plug translation only (usually 0)
        x = tau_y / tau_w
        return (np.pi * R**4 * G / (8.0 * mu_p)) * (1.0 - 4.0 * x / 3.0 + x**4 / 3.0) \
            + np.pi * R**2 * u_s
    if model == "carreau":
        gamma_w = float(shear_rate(np.array([tau_w]), rheo)[0])
        u_s = slip_velocity(tau_w, gamma_w, slip)
        return _Q_profile_numeric(G, R, rheo) + np.pi * R**2 * u_s
    raise ValueError(f"unknown rheology model: {model}")


def _bisect(f, lo, hi, iters=80, tol=1e-12):
    """Bisection for monotone increasing f with f(lo) <= 0 <= f(hi)."""
    flo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm > 0:
            hi = mid
        else:
            lo, flo = mid, fm
        if hi - lo < tol * max(1.0, abs(hi)):
            break
    return 0.5 * (lo + hi)


def solve_G_for_Q(Q_target, R, rheo, slip):
    """Pressure gradient G (Pa/m) that delivers Q_target (laminar)."""
    if Q_target <= 0:
        return 0.0
    f = lambda G: Q_of_G(G, R, rheo, slip) - Q_target
    hi = 1.0
    while f(hi) < 0 and hi < 1e12:
        hi *= 4.0
    return _bisect(f, 0.0, hi)


def pipe_solution(Q_target, R, L, rheo, slip, nr=240):
    """Full laminar solution at given Q: dp, profiles, wall quantities."""
    G = solve_G_for_Q(Q_target, R, rheo, slip)
    r = np.linspace(0.0, R, nr)
    tau = r * G / 2.0
    gam = shear_rate(tau, rheo)
    tau_w = R * G / 2.0
    gamma_w = float(gam[-1])
    u_s = slip_velocity(tau_w, gamma_w, slip)
    # u(r) = u_s + int_r^R gamma dr'  (integrate inward from the wall)
    seg = 0.5 * (gam[:-1] + gam[1:]) * np.diff(r)
    integ = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    u = u_s + integ
    Q_check = 2.0 * np.pi * _trapezoid(u * r, r)
    U = Q_target / (np.pi * R**2)
    return {
        "G": G, "dp": G * L, "r": r, "u": u, "tau": tau, "gamma": gam,
        "tau_w": tau_w, "gamma_w": gamma_w, "u_s": u_s, "U": U,
        "Q": Q_target, "Q_check": Q_check,
    }


def generalized_Re(Q, R, rho, rheo, gamma_w):
    """Regime Reynolds number: Re (Newtonian), Re_MR (power-law), Re_app else."""
    D = 2.0 * R
    U = Q / (np.pi * R**2)
    model = rheo["model"]
    if model == "newtonian":
        return rho * U * D / rheo["mu"]
    if model == "powerlaw":
        n, K = rheo["n"], rheo["K"]
        return rho * D**n * U ** (2.0 - n) / (K * 8.0 ** (n - 1.0) * ((3.0 * n + 1.0) / (4.0 * n)) ** n)
    mu_app = viscosity_for_pump(rheo, gamma_w)
    return rho * U * D / mu_app


# ----------------------------------------------------------------------------
# Turbulent pipe flow (fallbacks; the design case is laminar)
# ----------------------------------------------------------------------------

def haaland_f(Re, eps_D):
    """Darcy friction factor, Haaland approximation to Colebrook."""
    if Re <= 0:
        return 0.0
    return (-1.8 * np.log10((eps_D / 3.7) ** 1.11 + 6.9 / Re)) ** -2


def turbulent_dp_newtonian(Q, R, L, rho, mu, eps, b_slip=0.0):
    D = 2.0 * R
    U = Q / (np.pi * R**2)
    nu = mu / rho
    Re = rho * U * D / mu
    if b_slip <= 0:
        f = haaland_f(Re, eps / D)
        return f * (L / D) * 0.5 * rho * U**2, f
    # slip: log law shifted by DeltaU+ = b+ (small-slip), solve for u_tau
    def resid(u_tau):
        b_plus = b_slip * u_tau / nu
        return u_tau * ((1.0 / KAPPA) * np.log(R * u_tau / nu) + B_LOG + b_plus
                        - 3.0 / (2.0 * KAPPA)) - U
    lo, hi = 1e-9, max(U, 1e-6)
    while resid(hi) < 0 and hi < 1e6:
        hi *= 2.0
    u_tau = _bisect(resid, lo, hi)
    dp = 2.0 * L * rho * u_tau**2 / R
    f = 8.0 * u_tau**2 / U**2 if U > 0 else 0.0
    return dp, f


def turbulent_dp_powerlaw(Q, R, L, rho, rheo):
    """Dodge-Metzner correlation (no slip)."""
    D = 2.0 * R
    U = Q / (np.pi * R**2)
    n = rheo["n"]
    Re_MR = generalized_Re(Q, R, rho, rheo, 0.0)
    f = 0.316 * max(Re_MR, 1.0) ** -0.25  # initial guess (Blasius-like)
    for _ in range(100):
        rhs = (4.0 / n**0.75) * np.log10(max(Re_MR * f ** (1.0 - n / 2.0), 1e-12)) \
            - 0.4 / n**1.2
        if rhs <= 0:
            break
        f_new = 1.0 / rhs**2
        if abs(f_new - f) < 1e-12:
            f = f_new
            break
        f = f_new
    return f * (L / D) * 0.5 * rho * U**2, f


def pipe_dp(Q, R, L, rho, rheo, slip, eps=0.0):
    """
    Pressure drop for one pipe segment at flow Q, with regime selection.
    Returns (dp, regime, sol) where sol is the laminar solution dict
    (profiles always from the laminar constitutive integration; in turbulent
    regime the profile shown is the laminar one and is flagged by regime).
    """
    sol = pipe_solution(Q, R, L, rheo, slip)
    Re = generalized_Re(Q, R, rho, rheo, sol["gamma_w"])
    sol["Re"] = Re
    U = sol["U"]
    if Re <= 2100.0 or Q <= 0:
        sol["f"] = (2.0 * sol["G"] * 2.0 * R / (rho * U**2)) if U > 0 else 0.0
        return sol["dp"], "laminar", sol
    if rheo["model"] == "newtonian":
        b = slip["b"] if slip["model"] == "navier" else 0.0
        dp, f = turbulent_dp_newtonian(Q, R, L, rho, rheo["mu"], eps, b)
        sol["f"] = f
        return dp, "turbulent", sol
    if rheo["model"] == "powerlaw":
        dp, f = turbulent_dp_powerlaw(Q, R, L, rho, rheo)
        sol["f"] = f
        return dp, "turbulent", sol
    # Carreau / Bingham turbulent: apparent-viscosity Newtonian fallback (flagged)
    mu_app = viscosity_for_pump(rheo, sol["gamma_w"])
    dp, f = turbulent_dp_newtonian(Q, R, L, rho, mu_app, eps, 0.0)
    sol["f"] = f
    return dp, "turbulent (mu_app approx)", sol


# ----------------------------------------------------------------------------
# Filter (optional unit)
# ----------------------------------------------------------------------------

def kozeny_carman_k(dp_particle, eps_bed):
    """Permeability from the hydraulic-radius argument."""
    return eps_bed**3 * dp_particle**2 / (180.0 * (1.0 - eps_bed) ** 2)


def filter_dp(Q, rho, mu_app, filt, V_throughput=0.0):
    """Darcy + Forchheimer + cake (Ruth) pressure drop."""
    A = filt["A"]
    U = Q / A
    k = kozeny_carman_k(filt["d_p"], filt["eps"])
    dp = mu_app * U * filt["L"] / k
    dp += filt.get("beta", 0.0) * rho * U**2 * filt["L"]  # Forchheimer
    if filt.get("cake", False):
        w = filt["c_s"] * V_throughput / A  # cake mass per area (kg/m^2)
        dp += mu_app * filt["alpha_c"] * w * U
    return dp


# ----------------------------------------------------------------------------
# System curve and pumps
# ----------------------------------------------------------------------------

def system_dp(Q, cfg, V_throughput=0.0):
    """
    Total pressure the pump must deliver at flow Q.
    cfg keys: rho, rheo, slip, R_pipe, L_riser, L_horiz, H_lift,
              d_nozzle, Cd_nozzle, submerged_depth, K_minors, eps_pipe,
              filter (dict or None)
    Returns dict of components + total + pipe solutions.
    """
    rho, rheo, slip = cfg["rho"], cfg["rheo"], cfg["slip"]
    R = cfg["R_pipe"]
    dp_riser, reg_r, sol_r = pipe_dp(Q, R, cfg["L_riser"], rho, rheo, slip, cfg.get("eps_pipe", 0.0))
    dp_horiz, reg_h, sol_h = pipe_dp(Q, R, cfg["L_horiz"], rho, rheo, slip, cfg.get("eps_pipe", 0.0))
    dp_static = rho * G_GRAV * cfg["H_lift"]
    A_n = np.pi * cfg["d_nozzle"]**2 / 4.0
    U_n = Q / A_n if A_n > 0 else 0.0
    dp_nozzle = 0.5 * rho * U_n**2 / cfg["Cd_nozzle"]**2 \
        + rho * G_GRAV * cfg.get("submerged_depth", 0.0)
    U_p = Q / (np.pi * R**2)
    dp_minors = cfg.get("K_minors", 0.0) * 0.5 * rho * U_p**2
    dp_filt = 0.0
    if cfg.get("filter"):
        mu_app = viscosity_for_pump(rheo, sol_r["gamma_w"])
        dp_filt = filter_dp(Q, rho, mu_app, cfg["filter"], V_throughput)
    total = dp_riser + dp_horiz + dp_static + dp_nozzle + dp_minors + dp_filt
    return {
        "riser": dp_riser, "horiz": dp_horiz, "static": dp_static,
        "nozzle": dp_nozzle, "minors": dp_minors, "filter": dp_filt,
        "total": total, "regime": reg_r, "sol": sol_r, "U_nozzle": U_n,
    }


# Hydraulic-Institute-style viscous derating (approximate chart values)
_DERATE_MU = np.array([1, 10, 50, 100, 200, 500, 1000, 2000, 5000], dtype=float)
_DERATE_CQ = np.array([1.00, 0.99, 0.97, 0.95, 0.92, 0.86, 0.79, 0.70, 0.55])
_DERATE_CH = np.array([1.00, 0.99, 0.96, 0.93, 0.89, 0.81, 0.72, 0.61, 0.45])


def derating(mu_cP):
    x = np.log10(max(mu_cP, 1.0))
    xs = np.log10(_DERATE_MU)
    return float(np.interp(x, xs, _DERATE_CQ)), float(np.interp(x, xs, _DERATE_CH))


def pump_dp(Q, pump, rho, mu_app):
    """Pressure the pump delivers at flow Q. mu_app in Pa.s."""
    if pump["type"] == "pd":
        # Q = N*V_rev - C_slip*dp/mu  ->  dp = (N*V_rev - Q)*mu/C_slip
        Q_disp = pump["N_rps"] * pump["V_rev"]
        if pump["C_slip"] <= 0:
            return np.inf if Q < Q_disp else -np.inf
        return (Q_disp - Q) * mu_app / pump["C_slip"]
    if pump["type"] == "centrifugal":
        C_Q, C_H = derating(mu_app * 1000.0)
        frac = Q / (pump["Qmax"] * C_Q)
        return rho * G_GRAV * pump["H0"] * C_H * max(0.0, 1.0 - frac**2)
    raise ValueError(f"unknown pump type: {pump['type']}")


def operating_point(cfg, pump, V_throughput=0.0):
    """Solve pump_dp(Q) = system_dp(Q). Returns dict with Q_op etc."""
    rheo = cfg["rheo"]

    def resid(Q):
        sysd = system_dp(Q, cfg, V_throughput)
        mu_app = viscosity_for_pump(rheo, sysd["sol"]["gamma_w"])
        return pump_dp(Q, pump, cfg["rho"], mu_app) - sysd["total"]

    if pump["type"] == "pd":
        Q_hi = pump["N_rps"] * pump["V_rev"]
    else:
        C_Q, _ = derating(viscosity_for_pump(rheo, 100.0) * 1000.0)
        Q_hi = pump["Qmax"] * C_Q
    lo, hi = 0.0, Q_hi
    if resid(hi) > 0:
        Q_op = hi  # pump overwhelms system over full range (shouldn't happen)
    elif resid(lo) < 0:
        Q_op = 0.0  # pump cannot overcome static head
    else:
        Q_op = _bisect(lambda Q: -resid(Q), lo, hi, iters=60)
    sysd = system_dp(Q_op, cfg, V_throughput)
    mu_app = viscosity_for_pump(rheo, sysd["sol"]["gamma_w"])
    return {
        "Q": Q_op, "dp": sysd["total"], "system": sysd, "mu_app": mu_app,
        "P_hyd": Q_op * sysd["total"],
        "P_shaft": Q_op * sysd["total"] / pump.get("eta", 0.7) if Q_op > 0 else 0.0,
    }


# ----------------------------------------------------------------------------
# Batch transfer (tote -> tank, quasi-steady)
# ----------------------------------------------------------------------------

def batch_transfer(cfg, pump, V_tote, A_tote, A_tank, V_heel, nozzle_elev,
                   n_steps=25):
    """
    Integrate the tote transfer. Levels evolve; static lift and nozzle
    submergence follow. Returns time series + total transfer time.
    nozzle_elev measured from the tote-bottom datum; tote surface height =
    V_remaining/A_tote; tank surface height measured from the same datum via
    cfg['tank_base_elev'] + (V_heel + V_added)/A_tank.
    """
    cfg = dict(cfg)
    tank_base = cfg.get("tank_base_elev", 0.0)
    dV = V_tote / n_steps
    t = 0.0
    rows = []
    for i in range(n_steps + 1):
        V_added = i * dV
        V_rem = V_tote - V_added
        h_tote = V_rem / A_tote
        h_tank = tank_base + (V_heel + V_added) / A_tank
        cfg["H_lift"] = nozzle_elev - h_tote
        cfg["submerged_depth"] = max(0.0, h_tank - nozzle_elev)
        op = operating_point(cfg, pump, V_throughput=V_added)
        rows.append({
            "t": t, "V_added": V_added, "h_tote": h_tote, "h_tank": h_tank,
            "Q": op["Q"], "dp": op["dp"], "P_shaft": op["P_shaft"],
            "H_lift": cfg["H_lift"], "submerged": cfg["submerged_depth"],
        })
        if i < n_steps:
            if op["Q"] <= 0:
                break
            t += dV / op["Q"]
    return {"rows": rows, "t_total": t, "completed": rows[-1]["V_added"] >= V_tote - 1e-12}


# ----------------------------------------------------------------------------
# Mooney slip diagnostic
# ----------------------------------------------------------------------------

def mooney_curves(rheo, slip, tau_w_list, R_list):
    """
    For each tau_w: apparent wall shear rate gamma_a = 8U/D vs 1/R.
    Slope of gamma_a vs 1/R is 4*u_s. Returns list of dicts with points,
    fitted slope, extracted u_s, and true u_s.
    """
    out = []
    for tau_w in tau_w_list:
        invR, ga = [], []
        for R in R_list:
            G = 2.0 * tau_w / R
            Q = Q_of_G(G, R, rheo, slip)
            U = Q / (np.pi * R**2)
            invR.append(1.0 / R)
            ga.append(8.0 * U / (2.0 * R))
        invR, ga = np.array(invR), np.array(ga)
        slope, intercept = np.polyfit(invR, ga, 1)
        # true u_s at this tau_w (gamma_w from constitutive law)
        gamma_w = float(shear_rate(np.array([tau_w]), rheo)[0])
        out.append({
            "tau_w": tau_w, "invR": invR, "gamma_a": ga,
            "slope": slope, "intercept": intercept,
            "u_s_extracted": slope / 4.0,
            "u_s_true": slip_velocity(tau_w, gamma_w, slip),
            "gamma_w_true": gamma_w,
        })
    return out


def enhancement_factor(G, R, rheo, slip):
    """Q_slip / Q_noslip at the same pressure gradient."""
    Qs = Q_of_G(G, R, rheo, slip)
    Q0 = Q_of_G(G, R, rheo, {"model": "none"})
    return Qs / Q0 if Q0 > 0 else np.nan
