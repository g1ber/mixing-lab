"""
app.py — 3D Mixing Lab, Phase 1: the transfer line.

Tote (330 gal viscous detergent) -> pump -> riser -> horizontal run -> nozzle
-> stirred tank. Generalized-Newtonian rheology, wall slip (Navier / Mooney)
explored against no-slip, PD vs centrifugal pump, batch transfer.
Tank 3D model arrives in Phase 2; theory for Phase 1 units is in the Theory tab.

Run: streamlit run app.py
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

import physics as ph

GAL_TO_M3 = 3.785411784e-3
FT_TO_M = 0.3048

st.set_page_config(page_title="3D Mixing Lab — Phase 1: Transfer Line", layout="wide")
st.title("3D Mixing Lab — Phase 1: Transfer Line")
st.caption("Tote → pump → riser → horizontal run → nozzle → stirred tank. "
           "Tank 3D model comes in Phase 2.")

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

tab_line, tab_theory = st.tabs(["Transfer line", "Theory"])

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

with tab_theory:
    st.markdown(r"""
### 1. The shell balance — stress before rheology

Take a cylindrical free body of fluid, radius $r$, length $L$, in steady
fully-developed pipe flow. Pressure pushes on its ends with force
$\Delta p\,\pi r^2$; shear on its curved surface resists with
$\tau(r)\,2\pi r L$. Balance gives, for **any** fluid,

$$\tau(r) = \frac{r\,\Delta p}{2L}, \qquad \tau_w = \frac{R\,\Delta p}{2L}.$$

The stress distribution is statics. The constitutive law $\dot\gamma(\tau)$
then picks the velocity profile, and slip only adds a wall offset. The flow
rate follows from integrating the profile (Rabinowitsch–Mooney integral):

$$Q = \pi \int_0^R r^2 \dot\gamma(r)\,dr + \pi R^2 u_s.$$

### 2. Constitutive laws and profiles

**Newtonian** $\tau = \mu\dot\gamma$: the parabola
$u(r) = \frac{\Delta p}{4\mu L}(R^2-r^2) + u_s$, and $f = 64/Re$.

**Power-law** $\tau = K\dot\gamma^{\,n}$: profile exponent $(n+1)/n$,
wall shear rate $\dot\gamma_w = \left(\frac{3n+1}{4n}\right)\frac{8U}{D}$
(Rabinowitsch–Mooney correction). With the Metzner–Reed Reynolds number

$$Re_{MR} = \frac{\rho D^n U^{2-n}}{K\,8^{\,n-1}\left(\frac{3n+1}{4n}\right)^n},$$

the laminar friction law $f = 64/Re_{MR}$ survives unchanged.

**Bingham** $\tau = \tau_y + \mu_p\dot\gamma$: a solid plug rides in the core
where $\tau < \tau_y$. Buckingham–Reiner:

$$Q = \frac{\pi R^4 \Delta p}{8\mu_p L}\left[1 - \frac{4}{3}\frac{\tau_y}{\tau_w} + \frac{1}{3}\left(\frac{\tau_y}{\tau_w}\right)^4\right] + \pi R^2 u_s,$$

and nothing moves until $\Delta p > \Delta p_y = 4L\tau_y/D$.

**Carreau**: $\mu(\dot\gamma) = \mu_\infty + (\mu_0-\mu_\infty)(1+(\lambda\dot\gamma)^2)^{(n-1)/2}$ —
no closed form; the app inverts $\tau(\dot\gamma)$ numerically and uses the
same integral.

### 3. Wall slip

Navier's condition: $u_s = b\,\dot\gamma_w$. The slip length $b$ is an
**extrapolation length**: extend the near-wall profile linearly and it
reaches zero a distance $b$ *inside* the solid. A thin solvent-rich wall
layer of thickness $\delta$ and viscosity $\mu_s$ produces apparent slip
$b = \delta\left(\mu/\mu_s - 1\right)$.

At fixed $\Delta p$ the flow enhancement over no-slip is

$$\frac{Q}{Q_0} = 1 + \frac{4b}{R} \quad\text{(Newtonian)}, \qquad
\frac{Q}{Q_0} = 1 + \frac{b}{R}\cdot\frac{3n+1}{n} \quad\text{(power-law)}.$$

At fixed $Q$, $\Delta p$ and $f$ drop by the same factor. Limits:
$b \to 0$ recovers no-slip exactly; $b/R \to \infty$ gives plug flow with
$\Delta p \to 0$.

**Mooney's method** measures slip without knowing the constitutive law. At
fixed $\tau_w$, the apparent wall shear rate obeys

$$\dot\gamma_a = \frac{8U}{D} = \dot\gamma_{\text{true}}(\tau_w) + \frac{8u_s}{D},$$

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

### 5. Nozzle

Bernoulli along a streamline through the contraction, corrected by the
discharge coefficient: $\Delta p_{nozzle} \approx \frac{\rho U_n^2}{2 C_d^2}$.
A sharp contraction forms a vena contracta ($C_c \approx 0.61$ for a sharp
orifice) — the jet necks below the geometric area. Cavitation threatens
when the cavitation number $\sigma = (p - p_v)/(\frac{1}{2}\rho U_n^2)$
falls toward unity; for a viscous detergent at these speeds it does not.

### 6. Filter (optional unit)

A bundle of pores is a bundle of Poiseuille tubes: Darcy's law
$\Delta p = \mu U L/k$. The Kozeny–Carman permeability follows from the
hydraulic radius of the pore space,

$$k = \frac{\varepsilon^3 d_p^2}{180\,(1-\varepsilon)^2},$$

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
""")
