"""
app.py — 3D Mixing Lab.

Phase 1: transfer line — tote (330 gal viscous detergent) -> pump -> riser ->
horizontal run -> nozzle -> stirred tank. Generalized-Newtonian rheology,
wall slip (Navier / Mooney) explored against no-slip, PD vs centrifugal
pump, batch transfer.
Phase 2: the stirred tank in 3D — MAC-grid Navier-Stokes solve with impeller
drive region, baffles, recirculation loop, scalar blending with mu(c)
coupling. Solver validated in test_solver.py (Taylor-Green, lid-driven
cavity vs Ghia et al. 1982) before any mixing claim is made.

Run: streamlit run app.py
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

import physics as ph
import tank as tk

GAL_TO_M3 = 3.785411784e-3
FT_TO_M = 0.3048

st.set_page_config(page_title="3D Mixing Lab", layout="wide")
st.title("3D Mixing Lab")
st.caption("Phase 1: transfer line (tote → pump → riser → nozzle → tank). "
           "Phase 2: the stirred tank in 3D — Navier–Stokes solve, blending, "
           "recirculation.")

# ----------------------------------------------------------------------------
# Sidebar: fluid
# ----------------------------------------------------------------------------
sb = st.sidebar
sb.header("Fluid (tote detergent)")
rho = sb.slider("Density ρ (kg/m³)", 900.0, 1200.0, 1050.0, 5.0)
model = sb.selectbox("Rheology", ["Newtonian", "Power-law", "Carreau", "Bingham"])
if model == "Newtonian":
    mu_cP = sb.slider("Viscosity μ (cP)", 1.0, 5000.0, 1000.0, 10.0)
    rheo = {"model": "newtonian", "mu": mu_cP / 1000.0}
elif model == "Power-law":
    K = sb.slider("Consistency K (Pa·sⁿ)", 0.1, 100.0, 3.16, 0.01)
    n_pl = sb.slider("Index n", 0.2, 1.2, 0.5, 0.01)
    rheo = {"model": "powerlaw", "K": K, "n": n_pl}
    mu10 = K * 10.0 ** (n_pl - 1.0) * 1000.0
    mu100 = K * 100.0 ** (n_pl - 1.0) * 1000.0
    sb.caption(f"μ_app = {mu10:.0f} cP at γ̇=10 s⁻¹, {mu100:.0f} cP at 100 s⁻¹")
elif model == "Carreau":
    mu0_cP = sb.slider("μ₀ low-shear (cP)", 100.0, 50000.0, 5000.0, 100.0)
    muinf_cP = sb.slider("μ∞ high-shear (cP)", 1.0, 2000.0, 50.0, 5.0)
    lam = sb.slider("Time constant λ (s)", 0.01, 5.0, 0.5, 0.01)
    n_c = sb.slider("Index n", 0.1, 1.0, 0.4, 0.01)
    rheo = {"model": "carreau", "mu0": mu0_cP / 1000.0, "muinf": muinf_cP / 1000.0,
            "lam": lam, "n": n_c}
else:
    tau_y = sb.slider("Yield stress τ_y (Pa)", 0.0, 200.0, 20.0, 1.0)
    mu_p_cP = sb.slider("Plastic viscosity μ_p (cP)", 10.0, 5000.0, 800.0, 10.0)
    rheo = {"model": "bingham", "tau_y": tau_y, "mu_p": mu_p_cP / 1000.0}

sb.header("Wall slip (pipes)")
slip_model = sb.selectbox("Slip model", ["Navier", "None", "Mooney (stress-dependent)"])
if slip_model == "Navier":
    b_mm = sb.slider("Slip length b (mm)", 0.0, 50.0, 0.0, 0.5)
    slip = {"model": "navier", "b": b_mm / 1000.0}
    sb.caption("b = 0 is no-slip. Drag b up to explore slip.")
elif slip_model == "Mooney (stress-dependent)":
    tau_s = sb.slider("Critical slip stress τ_s (Pa)", 0.0, 500.0, 150.0, 5.0)
    beta_e4 = sb.slider("β (×10⁻⁴ m/(s·Pa))", 0.0, 50.0, 10.0, 0.5)
    slip = {"model": "mooney", "tau_s": tau_s, "beta": beta_e4 * 1e-4}
else:
    slip = {"model": "none"}

sb.header("Pump")
pump_type = sb.selectbox("Pump type", ["Positive displacement", "Centrifugal"])
if pump_type == "Positive displacement":
    N_rpm = sb.slider("Speed (rpm)", 100.0, 1800.0, 600.0, 10.0)
    V_rev_L = sb.slider("Displacement (L/rev)", 0.5, 10.0, 4.5, 0.1)
    C_slip_e8 = sb.slider("Internal slip coeff. (×10⁻⁸ m³)", 0.0, 10.0, 1.4, 0.1)
    eta = sb.slider("Efficiency η", 0.3, 0.95, 0.7, 0.01)
    pump = {"type": "pd", "N_rps": N_rpm / 60.0, "V_rev": V_rev_L / 1000.0,
            "C_slip": C_slip_e8 * 1e-8, "eta": eta}
else:
    H0 = sb.slider("Shutoff head H₀ (m)", 5.0, 80.0, 30.0, 1.0)
    Qmax_Ls = sb.slider("Runout flow (L/s, water)", 10.0, 200.0, 80.0, 1.0)
    eta = sb.slider("Efficiency η", 0.3, 0.95, 0.6, 0.01)
    pump = {"type": "centrifugal", "H0": H0, "Qmax": Qmax_Ls / 1000.0, "eta": eta}
    sb.caption("Head/flow derated for viscosity (HI-style chart, approximate).")

sb.header("Pipe run")
pipe_choice = sb.selectbox("Pipe ID", ['6" (150 mm)', '4" (100 mm)', '8" (200 mm)', "Custom"])
if pipe_choice == "Custom":
    D_mm = sb.slider("Pipe ID (mm)", 25.0, 300.0, 150.0, 1.0)
else:
    D_mm = {"4": 100.0, "6": 150.0, "8": 200.0}[pipe_choice[0]]
riser_ft = sb.slider("Riser height (ft)", 5.0, 40.0, 30.0, 0.5)
L_horiz = sb.slider("Horizontal length (m)", 0.0, 30.0, 6.0, 0.5)
eps_mm = sb.slider("Roughness ε (mm)", 0.0, 1.0, 0.045, 0.005)
K_minors = sb.slider("Minor-loss ΣK (entrance + elbows)", 0.0, 10.0, 2.3, 0.1)

sb.header("Nozzle")
d_noz_mm = sb.slider("Nozzle diameter (mm)", 25.0, 200.0, 100.0, 1.0)
Cd = sb.slider("Discharge coeff. C_d", 0.5, 1.0, 0.85, 0.01)
nozzle_elev = sb.slider("Nozzle elevation (m above tote base)", 0.0, 12.0, 9.14, 0.05)
sb.caption("9.14 m = free jet from riser top · 4.57 m = downcomer to tank rim · "
           "low values = submerged discharge.")

sb.header("Filter (optional)")
use_filter = sb.checkbox("Inline filter / strainer", value=False)
filt = None
if use_filter:
    d_p_mm = sb.slider("Particle/pore size d_p (mm)", 0.05, 5.0, 1.0, 0.05)
    eps_bed = sb.slider("Bed porosity ε", 0.3, 0.6, 0.4, 0.01)
    L_f = sb.slider("Bed depth (m)", 0.05, 1.0, 0.3, 0.05)
    A_f = sb.slider("Filter area (m²)", 0.01, 1.0, 0.1, 0.01)
    cake = sb.checkbox("Cake growth", value=False)
    filt = {"d_p": d_p_mm / 1000.0, "eps": eps_bed, "L": L_f, "A": A_f,
            "beta": 0.0, "cake": cake, "c_s": 5.0, "alpha_c": 1e10}

sb.header("Batch / tank (levels only in Phase 1)")
tote_gal = sb.slider("Tote volume (gal)", 50.0, 400.0, 330.0, 5.0)
A_tote = sb.slider("Tote footprint (m²)", 0.5, 2.0, 1.2, 0.05)
D_tank = sb.slider("Tank diameter (m)", 1.0, 3.0, 1.67, 0.01)
heel_kg = sb.slider("Heel mass in tank (kg)", 0.0, 10000.0, 8000.0, 100.0)
heel_rho = sb.slider("Heel density (kg/m³)", 950.0, 1100.0, 1030.0, 5.0)

V_tote = tote_gal * GAL_TO_M3
A_tank = np.pi * D_tank**2 / 4.0
V_heel = heel_kg / heel_rho
L_riser = riser_ft * FT_TO_M
h_tote0 = V_tote / A_tote

cfg = {
    "rho": rho, "rheo": rheo, "slip": slip,
    "R_pipe": D_mm / 2000.0, "L_riser": L_riser, "L_horiz": L_horiz,
    "H_lift": nozzle_elev - h_tote0,
    "d_nozzle": d_noz_mm / 1000.0, "Cd_nozzle": Cd, "submerged_depth": 0.0,
    "K_minors": K_minors, "eps_pipe": eps_mm / 1000.0, "filter": filt,
    "tank_base_elev": 0.0,
}


@st.cache_data(show_spinner=False)
def cached_op(cfg, pump):
    return ph.operating_point(cfg, pump)


@st.cache_data(show_spinner=False)
def cached_batch(cfg, pump, V_tote, A_tote, A_tank, V_heel, nozzle_elev):
    return ph.batch_transfer(cfg, pump, V_tote, A_tote, A_tank, V_heel,
                             nozzle_elev, n_steps=15)


op = cached_op(cfg, pump)
sysd = op["system"]
sol = sysd["sol"]
Q_op = op["Q"]

tab_line, tab_tank, tab_theory = st.tabs(["Transfer line", "Tank 3D", "Theory"])

with tab_line:
    if Q_op <= 0:
        st.error("The pump cannot overcome the system at any flow "
                 "(static head / start-up pressure too high). "
                 "Increase pump size or reduce lift.")
    else:
        bt = cached_batch(cfg, pump, V_tote, A_tote, A_tank, V_heel, nozzle_elev)
        enh = ph.enhancement_factor(sol["G"], cfg["R_pipe"], rheo, slip)

        c = st.columns(6)
        c[0].metric("Flow Q", f"{Q_op*1000:.1f} L/s", f"{Q_op/GAL_TO_M3*60:.0f} gpm")
        c[1].metric("Δp total", f"{op['dp']/1e5:.2f} bar", f"{op['dp']/1000:.0f} kPa")
        c[2].metric("Transfer time", f"{bt['t_total']:.0f} s",
                    "target < 30 s" if bt["t_total"] < 30 else "over 30 s target")
        c[3].metric("Shaft power", f"{op['P_shaft']/1000:.1f} kW")
        c[4].metric("Regime", sysd["regime"], f"Re = {sol['Re']:.0f}")
        c[5].metric("Slip u_s", f"{sol['u_s']*1000:.0f} mm/s",
                    f"enhancement ×{enh:.2f}" if np.isfinite(enh) else "")

        c = st.columns(6)
        c[0].metric("Mean velocity U", f"{sol['U']:.2f} m/s")
        c[1].metric("Wall shear γ̇_w", f"{sol['gamma_w']:.0f} s⁻¹")
        c[2].metric("Wall stress τ_w", f"{sol['tau_w']:.0f} Pa")
        c[3].metric("μ_app at wall", f"{op['mu_app']*1000:.0f} cP")
        c[4].metric("Nozzle exit U", f"{sysd['U_nozzle']:.1f} m/s")
        c[5].metric("Friction factor f", f"{sol['f']:.4f}")

        if sysd["regime"].startswith("turbulent"):
            st.info("Turbulent regime: Δp uses Colebrook / Dodge–Metzner; the "
                    "profile plots below still show the laminar constitutive "
                    "profile and are indicative only.")
        if rheo["model"] == "bingham":
            dp_y = 4 * (L_riser + L_horiz) * rheo["tau_y"] / (D_mm / 1000.0)
            st.caption(f"Bingham start-up pressure for the line: Δp_y = {dp_y/1000:.1f} kPa.")

        # --- Δp budget -------------------------------------------------------
        st.subheader("Pressure budget at the operating point")
        labels = ["Riser friction", "Horizontal friction", "Static lift",
                  "Nozzle", "Minors", "Filter"]
        vals = [sysd["riser"], sysd["horiz"], sysd["static"],
                sysd["nozzle"], sysd["minors"], sysd["filter"]]
        fig, ax = plt.subplots(figsize=(8.5, 1.9))
        left = 0.0
        for lab, v in zip(labels, vals):
            if v > 0:
                ax.barh([0], [v / 1000.0], left=left / 1000.0, label=lab)
                left += v
        ax.set_xlabel("Δp (kPa)")
        ax.set_yticks([])
        ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, 1.55))
        ax.grid(axis="x", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

        # --- pump vs system curve -------------------------------------------
        st.subheader("Operating point: pump curve ∩ system curve")
        Q_hi = (pump["N_rps"] * pump["V_rev"] if pump["type"] == "pd"
                else pump["Qmax"] * 1.05)
        Qs = np.linspace(0.02 * Q_hi, Q_hi, 25)
        dp_sys, dp_pmp = [], []
        for Q in Qs:
            s = ph.system_dp(Q, cfg)
            dp_sys.append(s["total"] / 1000.0)
            mu_a = ph.viscosity_for_pump(rheo, s["sol"]["gamma_w"])
            dp_pmp.append(ph.pump_dp(Q, pump, rho, mu_a) / 1000.0)
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.plot(Qs * 1000, dp_sys, label="System")
        ax.plot(Qs * 1000, np.clip(dp_pmp, -50, None), label="Pump")
        ax.plot([Q_op * 1000], [op["dp"] / 1000], "o", ms=9, label="Operating point")
        ax.set_xlabel("Q (L/s)")
        ax.set_ylabel("Δp (kPa)")
        ax.set_ylim(0, max(1.6 * op["dp"] / 1000.0, 100.0))
        ax.grid(alpha=0.3)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        # --- velocity profiles: slip vs no-slip ------------------------------
        st.subheader("Velocity profile — slip vs no-slip (same Q)")
        sol_ns = ph.pipe_solution(Q_op, cfg["R_pipe"], L_riser + L_horiz,
                                  rheo, {"model": "none"})
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
        r_mm = sol["r"] * 1000.0
        axes[0].plot(sol["u"], r_mm, label=f"current slip (Δp={sol['dp']/1000:.0f} kPa)")
        axes[0].plot(sol_ns["u"], r_mm, "--", label=f"no-slip (Δp={sol_ns['dp']/1000:.0f} kPa)")
        axes[0].set_xlabel("u (m/s)")
        axes[0].set_ylabel("r (mm)")
        axes[0].legend(fontsize=8)
        axes[1].plot(sol["tau"], r_mm)
        axes[1].set_xlabel("τ(r) (Pa)")
        axes[2].plot(sol["gamma"], r_mm)
        axes[2].set_xlabel("γ̇(r) (s⁻¹)")
        for ax in axes:
            ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("τ(r) is set by statics (shell balance) and does not depend on "
                   "slip; slip only adds the wall offset u_s to u(r). Δp shown is "
                   "for the full line length (riser + horizontal) at the same Q.")

        # --- Mooney diagnostic ------------------------------------------------
        st.subheader("Mooney slip diagnostic: γ̇_a vs 1/R at fixed τ_w")
        tau_list = [0.5 * sol["tau_w"], sol["tau_w"], 1.5 * sol["tau_w"]]
        curves = ph.mooney_curves(rheo, slip, tau_list, [0.025, 0.05, 0.075, 0.1, 0.125])
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for cv in curves:
            ax.plot(cv["invR"], cv["gamma_a"], "o",
                    label=f"τ_w={cv['tau_w']:.0f} Pa: u_s={cv['u_s_extracted']*1000:.0f} mm/s")
            xx = np.linspace(cv["invR"].min(), cv["invR"].max(), 10)
            ax.plot(xx, cv["slope"] * xx + cv["intercept"], "-")
        ax.set_xlabel("1/R (m⁻¹)")
        ax.set_ylabel("γ̇_a = 8U/D (s⁻¹)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Slope = 4u_s: slip velocity read off with no constitutive "
                   "assumption. Flat lines (slope 0) = no slip.")

        # --- batch traces ------------------------------------------------------
        st.subheader("Batch transfer: levels and Δp as the tote empties")
        rows = bt["rows"]
        tt = [r["t"] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
        axes[0].plot(tt, [r["h_tote"] for r in rows], label="tote surface")
        axes[0].plot(tt, [r["h_tank"] for r in rows], label="tank surface")
        axes[0].set_xlabel("t (s)")
        axes[0].set_ylabel("level (m)")
        axes[0].legend(fontsize=8)
        axes[1].plot(tt, [r["dp"] / 1000 for r in rows])
        axes[1].set_xlabel("t (s)")
        axes[1].set_ylabel("Δp (kPa)")
        axes[2].plot(tt, [r["Q"] * 1000 for r in rows])
        axes[2].set_xlabel("t (s)")
        axes[2].set_ylabel("Q (L/s)")
        for ax in axes:
            ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        if not bt["completed"]:
            st.warning("Batch did not complete: flow stopped before the tote emptied "
                       "(pump can no longer overcome the system).")

with tab_tank:
    st.subheader("Stirred tank in 3D — Navier–Stokes solve + blending")
    st.caption("MAC-grid projection solver (solver.py), validated against "
               "Taylor–Green decay and the Ghia et al. (1982) lid-driven cavity "
               "in test_solver.py. Impeller = drive region (solid-body rotation "
               "+ pumping component); baffles and cylinder are stair-stepped "
               "solid cells; rigid lid; μ(γ̇, c) by log-mixing; Smagorinsky "
               "eddy viscosity beyond the DNS range. A run takes ~1–4 min.")

    tc = st.columns(4)
    impeller = tc[0].selectbox("Impeller", ["pitched", "rushton"],
                               format_func=lambda s: "Pitched-blade 45°" if s == "pitched" else "Rushton")
    DT_ratio = tc[0].slider("Impeller D/T", 0.25, 0.6, 0.4, 0.01)
    N_rpm_t = tc[0].slider("Impeller speed (rpm)", 10.0, 300.0, 90.0, 1.0)
    k_pump = tc[0].slider("Pumping coeff. k_pump", 0.1, 0.8, 0.4, 0.05)
    Q_recirc_Ls = tc[1].slider("Recirculation Q (L/s)", 0.0, 100.0, 40.0, 1.0)
    use_transfer = tc[1].checkbox("Transfer jet (Phase-1 Q) for first t_transfer", value=True)
    c_heel = tc[1].slider("Heel detergent fraction c_heel", 0.5, 1.0, 0.87, 0.01)
    tc[1].caption("c = 1 is tote concentrate, c = 0 is water. c_heel = 0.87 ≈ "
                  "400 cP heel under log-mixing against a 1000 cP concentrate.")
    grid_choice = tc[2].selectbox("Grid", ["Coarse 16×16×40", "Default 20×20×48", "Fine 28×28×64"],
                                  index=1)
    t_end_t = tc[2].slider("Simulate to (s)", 60.0, 600.0, 180.0, 10.0)
    D_m = tc[2].select_slider("Molecular diffusivity D_m (m²/s)",
                              [1e-11, 1e-10, 1e-9, 1e-8], value=1e-9,
                              format_func=lambda v: f"{v:.0e}")
    H_liq = tc[3].slider("Liquid depth (m)", 2.0, 4.57, 4.12, 0.05)
    z_imp_frac = tc[3].slider("Impeller height (× H_liq)", 0.15, 0.5, 0.30, 0.01)
    baffles_on = tc[3].checkbox("4 baffles (T/12)", value=True)

    grid_map = {"Coarse 16×16×40": (16, 16, 40), "Default 20×20×48": (20, 20, 48),
                "Fine 28×28×64": (28, 28, 64)}
    N_grid = grid_map[grid_choice]
    D_imp = DT_ratio * D_tank
    N_rps_t = N_rpm_t / 60.0
    Q_transfer_t = Q_op if (use_transfer and Q_op > 0) else 0.0
    t_transfer_t = (V_tote / Q_op) if Q_op > 0 else 29.0

    # predicted final blend viscosity (log-mixing on mass fractions)
    m_tote = V_tote * rho
    c_final = (heel_kg * c_heel + m_tote * 1.0) / (heel_kg + m_tote)
    mu_conc_10 = float(ph.apparent_viscosity(10.0, rheo))
    mu_final = np.exp(c_final * np.log(mu_conc_10) + (1 - c_final) * np.log(1e-3))
    mu_heel = np.exp(c_heel * np.log(mu_conc_10) + (1 - c_heel) * np.log(1e-3))

    cc = st.columns(5)
    cc[0].metric("Heel μ (log-mix)", f"{mu_heel*1000:.0f} cP")
    cc[1].metric("Final blend μ", f"{mu_final*1000:.0f} cP",
                 "in 400–600 target" if 0.4 <= mu_final <= 0.6 else "outside 400–600 target")
    cc[2].metric("Impeller Re_i", f"{heel_rho * N_rps_t * D_imp**2 / mu_final:.0f}")
    cc[3].metric("Tip speed", f"{np.pi * D_imp * N_rps_t:.1f} m/s")
    cc[4].metric("Transfer jet", f"{Q_transfer_t*1000:.0f} L/s × {t_transfer_t:.0f} s"
                 if Q_transfer_t > 0 else "off")

    tank_cfg = dict(D_tank=D_tank, H_liq=H_liq, N=N_grid, rho=heel_rho,
                    impeller=impeller, D_imp=D_imp, z_imp_frac=z_imp_frac,
                    N_rps=N_rps_t, baffles=baffles_on,
                    Q_recirc=Q_recirc_Ls / 1000.0, Q_transfer=Q_transfer_t,
                    k_pump=k_pump)
    run_key = (str(sorted(tank_cfg.items())), str(rheo), c_heel, t_end_t, D_m,
               t_transfer_t)

    if st.button("Run tank simulation", type="primary"):
        bar = st.progress(0.0, text="Solving…")

        def prog(frac, tt, d):
            bar.progress(min(frac, 1.0),
                         text=f"t = {tt:.0f} s · σ_c = {d['c_std']:.3f} · "
                              f"P_drive = {d['P_drive']:.0f} W")

        res = tk.run_tank(rheo, mu_water=1e-3, c_heel=c_heel,
                          t_transfer=t_transfer_t, t_end=t_end_t, D_m=D_m,
                          progress=prog, **tank_cfg)
        bar.empty()
        st.session_state["tank_res"] = res
        st.session_state["tank_key"] = run_key

    if st.session_state.get("tank_key") == run_key and "tank_res" in st.session_state:
        res = st.session_state["tank_res"]
        s_t = res["solver"]
        fin = res["final"]
        # correlations (approximate, regime-flagged)
        Re_i = heel_rho * N_rps_t * D_imp**2 / mu_final
        Np_turb, Kp = (1.27, 41.0) if impeller == "pitched" else (5.0, 65.0)
        Np_corr = max(Np_turb, Kp / max(Re_i, 1.0))
        Nq_corr = 0.79 if impeller == "pitched" else 0.72
        theta_corr = 5.2 * (D_tank / D_imp) ** 2 / N_rps_t if N_rps_t > 0 else np.nan

        cc = st.columns(5)
        cc[0].metric("θ95 (solve)", f"{res['theta95']:.0f} s" if res["theta95"] else "> run",
                     f"corr ≈ {theta_corr:.0f} s")
        cc[1].metric("Np (drive power)", f"{fin['Np_avg']:.2f}", f"corr ≈ {Np_corr:.2f}")
        cc[2].metric("Nq (impeller flux)", f"{fin['Nq']:.2f}", f"corr ≈ {Nq_corr:.2f}")
        cc[3].metric("P_drive avg", f"{fin['P_drive_avg']:.0f} W")
        cc[4].metric("ε_avg", f"{fin['eps_avg']:.3f} W/kg")

        nu_blend = mu_final / heel_rho
        eta_k = (nu_blend**3 / max(fin["eps_avg"], 1e-12)) ** 0.25
        Delta = (s_t.hx * s_t.hy * s_t.hz) ** (1 / 3)
        regime = "DNS-range (grid resolves most motion)" if Re_i < 500 else \
            "LES-lite (Smagorinsky carries sub-grid dissipation)"
        st.caption(f"Regime: Re_i ≈ {Re_i:.0f} → {regime}. Grid Δ = {Delta*1000:.0f} mm, "
                   f"Kolmogorov η ≈ {eta_k*1000:.1f} mm (Δ/η ≈ {Delta/eta_k:.0f}), "
                   f"Batchelor λ_B ≈ {eta_k/np.sqrt(nu_blend/D_m)*1e6:.0f} µm. "
                   f"Scalar mass drift before correction: {s_t.scalar_drift*100:+.2f}%/step. "
                   "Np/Nq correlations are turbulent-regime values; at transitional "
                   "Re_i expect order-of-magnitude agreement only — disagreement is "
                   "reported, not tuned away.")

        # variance decay
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        sr = res["sigma_ref"] if res["sigma_ref"] else res["stds"].max()
        ax.plot(res["times"], res["stds"] / sr)
        ax.axhline(0.05, ls="--", color="gray", label="σ/σ₀ = 0.05 (θ95)")
        if Q_transfer_t > 0:
            ax.axvline(t_transfer_t, ls=":", color="gray", label="transfer ends")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("σ_c / σ₀")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

        # slices: vertical plane through axis (x-z at y = yc)
        snaps = res["snapshots"]
        snap_times = sorted(snaps.keys())
        pick = [snap_times[0], snap_times[len(snap_times) // 2], snap_times[-1]]
        j_mid = s_t.Ny // 2
        extent = [0, s_t.Lx, 0, s_t.Lz]
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
        for col, tt in enumerate(pick):
            c_snap = np.ma.masked_where(s_t.solid, snaps[tt]["c"])
            sp_snap = np.ma.masked_where(s_t.solid, snaps[tt]["speed"])
            im0 = axes[0, col].imshow(c_snap[:, j_mid, :].T, origin="lower",
                                      extent=extent, aspect="auto", vmin=0, vmax=1,
                                      cmap="viridis")
            axes[0, col].set_title(f"c at t = {tt:.0f} s", fontsize=10)
            im1 = axes[1, col].imshow(sp_snap[:, j_mid, :].T, origin="lower",
                                      extent=extent, aspect="auto", cmap="magma")
            axes[1, col].set_title(f"|u| at t = {tt:.0f} s", fontsize=10)
        fig.colorbar(im0, ax=axes[0, :], shrink=0.85, label="c")
        fig.colorbar(im1, ax=axes[1, :], shrink=0.85, label="m/s")
        for ax in axes.ravel():
            ax.set_xlabel("x (m)")
            ax.set_ylabel("z (m)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Vertical plane through the tank axis. White = outside the "
                   "cylinder / baffles. Watch the transfer-jet plume (offset "
                   "nozzle, right of axis) and the impeller circulation loop.")
    else:
        st.info("Set the tank controls and press **Run tank simulation**. "
                "Defaults: pitched-blade D/T = 0.4 at 90 rpm, recirculation "
                "40 L/s, transfer jet from the Phase-1 operating point.")

with tab_theory:
    st.markdown(r"""
### 1. The shell balance — stress before rheology

Take a cylindrical free body of fluid, radius $r$, length $L$, in steady
fully-developed pipe flow. Pressure pushes on its ends with force
$\Delta p\,\pi r^2$; shear on its curved surface resists with
$\tau(r)\,2\pi r L$. Balance gives, for **any** fluid,

$$
\tau(r) = \frac{r\,\Delta p}{2L}, \qquad \tau_w = \frac{R\,\Delta p}{2L}.
$$

The stress distribution is statics. The constitutive law $\dot\gamma(\tau)$
then picks the velocity profile, and slip only adds a wall offset. The flow
rate follows from integrating the profile (Rabinowitsch–Mooney integral):

$$
Q = \pi \int_0^R r^2 \dot\gamma(r)\,dr + \pi R^2 u_s.
$$

### 2. Constitutive laws and profiles

**Newtonian** $\tau = \mu\dot\gamma$: the parabola
$u(r) = \frac{\Delta p}{4\mu L}(R^2-r^2) + u_s$, and $f = 64/Re$.

**Power-law** $\tau = K\dot\gamma^{\,n}$: profile exponent $(n+1)/n$,
wall shear rate $\dot\gamma_w = \left(\frac{3n+1}{4n}\right)\frac{8U}{D}$
(Rabinowitsch–Mooney correction). With the Metzner–Reed Reynolds number

$$
Re_{MR} = \frac{\rho D^n U^{2-n}}{K\,8^{\,n-1}\left(\frac{3n+1}{4n}\right)^n},
$$

the laminar friction law $f = 64/Re_{MR}$ survives unchanged.

**Bingham** $\tau = \tau_y + \mu_p\dot\gamma$: a solid plug rides in the core
where $\tau < \tau_y$. Buckingham–Reiner:

$$
Q = \frac{\pi R^4 \Delta p}{8\mu_p L}\left[1 - \frac{4}{3}\frac{\tau_y}{\tau_w} + \frac{1}{3}\left(\frac{\tau_y}{\tau_w}\right)^4\right] + \pi R^2 u_s,
$$

and nothing moves until $\Delta p > \Delta p_y = 4L\tau_y/D$.

**Carreau**: $\mu(\dot\gamma) = \mu_\infty + (\mu_0-\mu_\infty)(1+(\lambda\dot\gamma)^2)^{(n-1)/2}$ —
no closed form; the app inverts $\tau(\dot\gamma)$ numerically and uses the
same integral.

**Turbulent friction.** The laminar laws above die at transition
($Re \approx 2100$ in the app) because eddies, not molecules, carry the
momentum. A geometric argument recovers the profile shape: an eddy at
distance $y$ from the wall can be at most $\sim y$ across, so with
Prandtl's mixing length $\ell = \kappa y$ the turbulent stress
$\tau_t \sim \rho(\ell\, du/dy)^2$ in the near-wall layer where
$\tau \approx \tau_w$ gives $du/dy = u_\tau/(\kappa y)$ — the log law

$$
u^+ = \frac{1}{\kappa}\ln y^+ + B, \qquad u_\tau = \sqrt{\tau_w/\rho},
\quad y^+ = \frac{y\,u_\tau}{\nu},
$$

with $\kappa = 0.41$, $B = 5.0$. Integrating the log law across the pipe
gives the Prandtl–Kármán friction law; wall roughness $\varepsilon$
shifts the log law downward once it pokes through the viscous sublayer
($y^+ \lesssim 5$). Colebrook interpolates the smooth and rough limits;
Haaland is its explicit approximation, and is what the app evaluates:

$$
\frac{1}{\sqrt{f}} = -2.0\log_{10}\left(\frac{\varepsilon/D}{3.7} +
\frac{2.51}{Re\sqrt{f}}\right) \quad\text{(Colebrook)}, \qquad
f \approx \left\{-1.8\log_{10}\left[\left(\frac{\varepsilon/D}{3.7}\right)^{1.11}
+ \frac{6.9}{Re}\right]\right\}^{-2} \quad\text{(Haaland)}.
$$

For power-law fluids Dodge–Metzner plays the same role with $Re_{MR}$:

$$
\frac{1}{\sqrt{f}} = \frac{4.0}{n^{0.75}}\log_{10}\left(Re_{MR}\,
f^{\,1-n/2}\right) - \frac{0.4}{n^{1.2}}.
$$

Carreau and Bingham have no accepted turbulent correlation; the app
falls back to Newtonian friction at the wall apparent viscosity and
flags the regime as approximate. With slip, the log law shifts up by
$\Delta U^+ \approx b^+$ (§3) and the app solves for $u_\tau$ directly.

### 3. Wall slip

Navier's condition: $u_s = b\,\dot\gamma_w$. The slip length $b$ is an
**extrapolation length**: extend the near-wall profile linearly and it
reaches zero a distance $b$ *inside* the solid. A thin solvent-rich wall
layer of thickness $\delta$ and viscosity $\mu_s$ produces apparent slip
$b = \delta\left(\mu/\mu_s - 1\right)$.

At fixed $\Delta p$ the flow enhancement over no-slip is

$$
\frac{Q}{Q_0} = 1 + \frac{4b}{R} \quad\text{(Newtonian)}, \qquad
\frac{Q}{Q_0} = 1 + \frac{b}{R}\cdot\frac{3n+1}{n} \quad\text{(power-law)}.
$$

At fixed $Q$, $\Delta p$ and $f$ drop by the same factor. Limits:
$b \to 0$ recovers no-slip exactly; $b/R \to \infty$ gives plug flow with
$\Delta p \to 0$.

**Mooney's method** measures slip without knowing the constitutive law. At
fixed $\tau_w$, the apparent wall shear rate obeys

$$
\dot\gamma_a = \frac{8U}{D} = \dot\gamma_{\text{true}}(\tau_w) + \frac{8u_s}{D},
$$

so a plot of $\dot\gamma_a$ against $1/R$ is a straight line of slope
$4u_s$. For yield-stress fluids slip often switches on only above a critical
wall stress: $u_s = \beta\,\max(0,\ \tau_w - \tau_s)$ (Mooney slip).

In turbulent flow, slip shifts the log law upward by
$\Delta U^+ \approx b^+ = b\,u_\tau/\nu$ — the superhydrophobic
drag-reduction route.

### 4. Pumps

**Centrifugal**: angular-momentum bookkeeping across the impeller gives the
Euler turbomachine equation $gH = U_2 V_{\theta 2} - U_1 V_{\theta 1}$.
Affinity laws: $Q \propto N$, $H \propto N^2$, $P \propto N^3$. Viscosity
derates head and flow (Hydraulic Institute chart; the app uses an
approximate interpolation, flagged as such).

**Positive displacement**: $Q = N V_{rev} - Q_{slip}$ with internal leakage
$Q_{slip} = C_{slip}\,\Delta p/\mu$ — leakage through fixed clearances is
Poiseuille flow, hence $\propto \Delta p/\mu$. The operating point is the
intersection of the pump curve with the system curve
$\Delta p_{sys}(Q) = \Delta p_{fric}(Q) + \rho g H_{lift} + \Delta p_{nozzle} + \Delta p_{minors}$.

**Minor losses.** Entrances, exits, elbows and valves each cost
$\Delta p = K\,\frac{1}{2}\rho U^2$. One case is pure momentum bookkeeping:
a sudden expansion from $U_1$ to $U_2$ loses exactly
$\Delta p = \frac{1}{2}\rho (U_1-U_2)^2$ (Borda–Carnot) — the kinetic
energy of the velocity difference is dissipated in the mixing zone
downstream, whatever the details of that zone. A pipe exit into a tank
is the extreme case $U_2 \to 0$: the whole dynamic head is lost. The app
lumps fittings into a single $\Sigma K$ (default 2.3 for entrance +
elbows) added to the system curve.

### 5. Nozzle, diffuser, and discharge into the tank

Bernoulli along a streamline through the contraction, corrected by the
discharge coefficient: $\Delta p_{nozzle} \approx \frac{\rho U_n^2}{2 C_d^2}$.
A sharp contraction forms a vena contracta ($C_c \approx 0.61$ for a sharp
orifice) — the jet necks below the geometric area. Cavitation threatens
when the cavitation number $\sigma = (p - p_v)/(\frac{1}{2}\rho U_n^2)$
falls toward unity; for a viscous detergent at these speeds it does not.

**Diffuser** — the nozzle run backwards. A gradual expansion trades
velocity for pressure: ideal recovery $C_p = 1 - (A_1/A_2)^2$ from
Bernoulli. Real recovery falls short because the adverse pressure
gradient thickens the boundary layer and, beyond a half-angle of
roughly $5$–$7^\circ$, separates it; the diffuser stalls and recovery
collapses toward the Borda–Carnot sudden-expansion value (§4). The
present train has no diffuser — the nozzle discharges straight into
the tank — but the same separation physics is what the tank inlet sees.

**Discharge into the tank.** A free round jet entrains the fluid around
it: volume flux grows roughly linearly with distance from the nozzle
while centerline velocity decays like $1/x$, so the jet is a mixer in
its own right — in the Phase-2 field the transfer jet appears as a
plume, not a pipe. If the nozzle is submerged (downcomer to the tank
rim), the tank liquid adds its hydrostatic head $\rho g h_{sub}$ to the
nozzle pressure drop and the jet discharges into liquid from the start;
the app's submergence control switches between the two, and the batch
integration (§7) moves the boundary as the tank fills.

### 6. Filter (optional unit)

A bundle of pores is a bundle of Poiseuille tubes: Darcy's law
$\Delta p = \mu U L/k$. The Kozeny–Carman permeability follows from the
hydraulic radius of the pore space,

$$
k = \frac{\varepsilon^3 d_p^2}{180\,(1-\varepsilon)^2},
$$

with a Forchheimer (inertial) correction $\beta\rho U^2 L$ at higher rates.
Cake growth adds a resistance proportional to deposited mass
(Ruth: $t/V$ linear in $V$). Note the porous face presents a
Beavers–Joseph slip condition, slip length $\sim\sqrt{k}$, to the pipe flow —
the same mathematics as §3, one unit over.

### 7. Batch transfer

Quasi-steady: at each instant the operating point is recomputed with the
current tote level (static lift) and tank level (nozzle submergence).
Transfer time $t = \int dV/Q(V)$. For a stiff PD pump $Q$ is nearly
constant and $t \approx V_{tote}/Q$.

---

## Phase 2 — the tank in three dimensions

### 8. The equations and the projection method

In the tank we solve incompressible Navier–Stokes with a
generalized-Newtonian viscosity:

$$
\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u}
= -\frac{1}{\rho}\nabla p + \frac{1}{\rho}\nabla\cdot\left[\mu(\dot\gamma, c)\left(\nabla\mathbf{u} + \nabla\mathbf{u}^{T}\right)\right],
\qquad \nabla\cdot\mathbf{u} = 0,
$$

plus advection–diffusion of the detergent fraction $c$. Pressure has no
evolution equation — it is whatever it must be to keep the flow
divergence-free. Chorin's projection splits each step: advect and diffuse
to get a provisional $\mathbf{u}^*$, then solve

$$
\nabla^2 p = \frac{\rho}{\Delta t}\nabla\cdot\mathbf{u}^*,
\qquad \mathbf{u} = \mathbf{u}^* - \frac{\Delta t}{\rho}\nabla p.
$$

Geometrically: $\mathbf{u}^*$ is projected onto the space of
divergence-free fields, and $\nabla p$ is the component that had to be
removed. The vorticity form $\partial_t\boldsymbol{\omega} +
(\mathbf{u}\cdot\nabla)\boldsymbol{\omega} =
(\boldsymbol{\omega}\cdot\nabla)\mathbf{u} + \nu\nabla^2\boldsymbol{\omega}$
says what the impeller must do: stretch and fold vortex lines
($(\boldsymbol{\omega}\cdot\nabla)\mathbf{u}$) faster than viscosity
smears them out.

### 9. The MAC grid — why velocities live on faces

On a collocated grid, a checkerboard pressure field produces zero
discrete gradient — a spurious mode. The MAC (marker-and-cell) grid puts
$p$ and $c$ at cell centers and each velocity component on the face it
flows through. Then the discrete divergence of a cell is exactly the net
flux through its faces, and $\nabla\cdot\mathbf{u} = 0$ holds to solver
tolerance, not approximately. Walls, baffles and the cylinder are
stair-stepped solid cells; the pressure sees a no-through-flow (Neumann)
condition at their faces. The impeller is a *drive region*: faces in the
swept volume are relaxed toward solid-body rotation $\boldsymbol{\Omega}\times\mathbf{r}$
plus a pumping component (axial for pitched-blade, radial for Rushton),
then the projection lets fluid pass through the impeller plane — the
discharge magnitude is partly prescribed, the tank-scale circulation
emerges. Advection is MacCormack-corrected semi-Lagrangian (2nd-order,
limited); plain semi-Lagrangian was measured 15–25% too dissipative on
the Taylor–Green test and rejected.

**Validation before any mixing claim** (`test_solver.py`): Taylor–Green
energy decay $E \sim e^{-4\nu t}$ within 4% at $t=2$; lid-driven cavity
centerline vs Ghia et al. (1982) to max error 0.004 at $Re=100$ on a
$48^2$ grid; $\max|\nabla\cdot\mathbf{u}| \sim 10^{-13}$ with the direct
Poisson solve ($10^{-6}$ with the SOR fallback); scalar mass drift
1.2% uncorrected, exact with the global rescale.

### 10. Impeller numbers: $Re_i$, $N_p$, $N_q$

$$
Re_i = \frac{\rho N D^2}{\mu}, \qquad
N_p = \frac{P}{\rho N^3 D^5}, \qquad
N_q = \frac{Q_{imp}}{N D^3}.
$$

For a shear-thinning blend, $\mu$ is evaluated at the Metzner–Otto average
shear rate $\dot\gamma_{avg} = k_s N$ ($k_s \approx 11$ pitched-blade).
Laminar: $N_p Re_i = K_p$ = const (power is viscous, $P \propto \mu N^2 D^3$).
Turbulent: $N_p$ = const (power is inertial, $P \propto \rho N^3 D^5$) —
pitched-blade $N_p \approx 1.27$, $N_q \approx 0.79$; Rushton
$N_p \approx 5$, $N_q \approx 0.72$. The app extracts $N_p$ from the
drive-region power and $N_q$ from the flux through the impeller plane and
prints both against these correlations; at transitional $Re_i$ only
order-of-magnitude agreement is expected.

### 11. Turbulence honesty: DNS, LES-lite, and the scales

The smallest eddies live at the Kolmogorov scale
$\eta = (\nu^3/\varepsilon)^{1/4}$ with $\varepsilon = P/(\rho V)$; scalar
structure survives down to the Batchelor scale
$\lambda_B = \eta/\sqrt{Sc}$, $Sc = \nu/D_m \sim 10^{5}$–$10^{6}$ here —
molecular diffusion is hopelessly slow at tank scale, so blending is
*stirring* (stretching interfaces until $\lambda_B$ is reached locally),
not diffusion. On a $20\times20\times48$ grid, $\Delta \approx 90$ mm
while $\eta \approx$ a few mm: the grid cannot see the cascade's end.
So the model is DNS only while $Re_i$ is a few hundred; beyond that a
Smagorinsky eddy viscosity $\nu_t = (C_s\Delta)^2\sqrt{2\mathbf{D}:\mathbf{D}}$
carries the sub-grid dissipation and the app says which regime a run is
in, with $\Delta/\eta$ printed. Blend time is measured from the variance
decay $\sigma_c^2(t)/\sigma_{c,0}^2$; $\theta_{95}$ is when
$\sigma_c/\sigma_{c,0} = 0.05$. The turbulent correlation
$N\theta_{95} \approx 5.2\,(T/D)^2$ (Grenville) is printed for contrast.

Diffusion timescales make the point quantitative: diffusion crosses a
length $L$ in $t_D \sim L^2/D_m$. Across the tank ($L \sim 1$ m,
$D_m \sim 10^{-9}$ m²/s) that is $\sim 10^9$ s — decades; across a
Batchelor-scale striation ($\lambda_B \sim 10\ \mu$m) it is $\sim 0.1$ s.
The Péclet number $Pe = UL/D_m \sim 10^{8}$–$10^{9}$ here says advection
wins at every scale the grid can see; stirring's whole job is to stretch
and fold interfaces until the remaining diffusion distance is
microscopic, and only then does $D_m$ finish the blend.

### 12. The $\mu(c)$ coupling and the recirculation loop

Viscosity couples back to concentration by log-mixing (the same rule as
the Phase-1 dilution arithmetic):

$$
\ln \mu(\dot\gamma, c) = c\,\ln \mu_{conc}(\dot\gamma) + (1-c)\,\ln \mu_{water}.
$$

A pocket of concentrate is therefore a pocket of high viscosity that
resists being torn apart — the solve sees this through
$\mu(\dot\gamma(\mathbf{x},t), c(\mathbf{x},t))$ at every cell. The
recirculation loop (bottom outlet → pump → top return nozzle) enters as
prescribed-velocity patches; its turnover time $V/Q_{recirc} \approx 225$ s
at 40 L/s is the clock the impeller circulation competes with. Which one
wins — impeller pumping $Q_{imp} = N_q N D^3$ or the loop — is read off
the solved field, not assumed.

### 13. Regime map — which physics is running

| Unit | Number | Regimes |
|---|---|---|
| Pipe | $Re$ or $Re_{MR}$ | laminar ($< 2100$): §1–2 profiles; turbulent: Colebrook / Dodge–Metzner (§2) |
| Pipe wall | $b/R$ | $\ll 1$: no-slip; $\sim 0.1$: slip enhancement $1 + 4b/R$; $\gg 1$: plug flow (§3) |
| Nozzle | $\sigma$ | $\gg 1$: no cavitation; $\to 1$: cavitation risk (§5) |
| Filter | $Re_p = \rho U d_p/\mu$ | $< 1$: Darcy; larger: Forchheimer correction (§6) |
| Tank | $Re_i$ | $< 10$: laminar, $N_p Re_i = K_p$; $10$–$10^4$: transitional; $> 10^4$: turbulent, $N_p$ const (§10) |
| Tank grid | $\Delta/\eta$ | $\lesssim 1$: DNS; $\gg 1$: Smagorinsky sub-grid model (§11) |
| Blending | $Pe = UL/D_m$ | $\gg 1$: stirring-limited; $\sim 1$: diffusion-limited (§11) |

The default operating point sits at pipe $Re \approx 380$ (laminar,
slip-sensitive), tank $Re_i \approx 1500$ (transitional),
$\Delta/\eta$ of order 20 (LES-lite) and $Pe \sim 10^{8}$ — the app
prints $Re$, $Re_i$ and $\Delta/\eta$ with each run so the regime is
never a guess.
""")
