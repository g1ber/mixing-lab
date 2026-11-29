"""
solver.py — 3D incompressible Navier-Stokes on a MAC (staggered) grid.

Chorin projection method:
  1. semi-Lagrangian advection (unconditionally stable, mildly dissipative)
  2. explicit diffusion with frozen, spatially-varying viscosity
     (mu(gamma_dot, c) at cell centers, averaged to faces) + Smagorinsky
     eddy viscosity
  3. pressure Poisson solve (red-black SOR, warm-started) with Neumann
     conditions at solid / prescribed-velocity faces
  4. velocity correction; prescribed faces re-imposed

Boundary modes per axis: 'periodic' (wrap) or 'wall' (solid-mask geometry).
In wall mode, geometry enters through a cell-centered `solid` mask
(stair-stepped cylinder, baffles); faces between fluid and solid are
prescribed-velocity faces (default 0). Impeller action is a *drive region*:
faces inside the swept volume are relaxed toward a target velocity
(solid-body rotation + pumping component) before projection, so fluid passes
through the impeller plane and the tank-scale circulation emerges.

Scalar transport: semi-Lagrangian advection + explicit diffusion with
D = D_m + nu_t/Sc_t. Viscosity coupling mu(gamma_dot, c) by log-mixing
between concentrate rheology (physics.py) and water.

Stated approximations: frozen-viscosity Laplacian (no cross stress terms),
stair-stepped solids, semi-Lagrangian dissipation, coarse grid.
"""

import numpy as np

import physics as ph

try:
    import scipy.sparse as _sp
    import scipy.sparse.linalg as _spla
    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    _HAVE_SCIPY = False


def _shift(arr, axis, direction, periodic):
    """Neighbor array: arr shifted so result[i] = arr[i+direction] along axis.
    Periodic: roll. Wall: edge-replicate (Neumann)."""
    if periodic:
        return np.roll(arr, -direction, axis=axis)
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (1, 1)
    padded = np.pad(arr, pad, mode="edge")
    sl = [slice(None)] * arr.ndim
    sl[axis] = slice(1 + direction, 1 + direction + arr.shape[axis])
    return padded[tuple(sl)]


def _sample(arr, x, y, z, origin, h, periodic, return_minmax=False):
    """Trilinear sample of arr at physical points (x, y, z) (arrays).
    origin: physical coords of arr[0,0,0]; h: spacings; periodic: per-axis flags.
    Wall axes clip indices; periodic axes wrap.
    Optionally also return (min, max) of the 8 donor corners (MacCormack limiter)."""
    idx = []
    frac = []
    for ax, (coord, o, hh) in enumerate(zip((x, y, z), origin, h)):
        f = (coord - o) / hh
        n = arr.shape[ax]
        if not periodic[ax]:
            # clamp the sample point itself to the domain: clipping only
            # the indices (previous behavior) left frac computed from the
            # unclipped position, sampling a shifted interior point
            f = np.clip(f, 0.0, n - 1.0)
        i0 = np.floor(f).astype(int)
        if periodic[ax]:
            frac.append(f - i0)
            i0 = np.mod(i0, n)
            i1 = np.mod(i0 + 1, n)
        else:
            # frac recomputed after clipping i0 so f = n-1 samples the
            # boundary cell exactly (i0 = n-2, frac = 1)
            i0 = np.clip(i0, 0, n - 2) if n > 1 else i0 * 0
            frac.append(f - i0)
            i1 = np.clip(i0 + 1, 0, n - 1)
        idx.append((i0, i1))
    (ix0, ix1), (iy0, iy1), (iz0, iz1) = idx
    tx, ty, tz = frac
    c000 = arr[ix0, iy0, iz0]
    c100 = arr[ix1, iy0, iz0]
    c010 = arr[ix0, iy1, iz0]
    c110 = arr[ix1, iy1, iz0]
    c001 = arr[ix0, iy0, iz1]
    c101 = arr[ix1, iy0, iz1]
    c011 = arr[ix0, iy1, iz1]
    c111 = arr[ix1, iy1, iz1]
    val = (((c000 * (1 - tx) + c100 * tx) * (1 - ty)
            + (c010 * (1 - tx) + c110 * tx) * ty) * (1 - tz)
           + ((c001 * (1 - tx) + c101 * tx) * (1 - ty)
              + (c011 * (1 - tx) + c111 * tx) * ty) * tz)
    if return_minmax:
        stack = np.stack([c000, c100, c010, c110, c001, c101, c011, c111])
        return val, stack.min(axis=0), stack.max(axis=0)
    return val


class MACSolver:
    def __init__(self, Nx, Ny, Nz, Lx, Ly, Lz, rho=1000.0,
                 periodic=(False, False, False), Cs=0.17, Sc_t=0.9):
        self.Nx, self.Ny, self.Nz = Nx, Ny, Nz
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.hx, self.hy, self.hz = Lx / Nx, Ly / Ny, Lz / Nz
        self.h = (self.hx, self.hy, self.hz)
        self.rho = rho
        self.periodic = tuple(periodic)
        self.Cs = Cs
        self.Sc_t = Sc_t
        self.Delta = (self.hx * self.hy * self.hz) ** (1.0 / 3.0)

        px, py, pz = self.periodic
        self.u = np.zeros((Nx if px else Nx + 1, Ny, Nz))
        self.v = np.zeros((Nx, Ny if py else Ny + 1, Nz))
        self.w = np.zeros((Nx, Ny, Nz if pz else Nz + 1))
        self.p = np.zeros((Nx, Ny, Nz))
        self.c = np.zeros((Nx, Ny, Nz))
        self.mu_c = np.full((Nx, Ny, Nz), 1e-3)
        self.nu_t = np.zeros((Nx, Ny, Nz))
        self.solid = np.zeros((Nx, Ny, Nz), dtype=bool)

        # prescribed-face masks/values and impeller-drive masks/values
        self.u_fix = np.zeros_like(self.u, dtype=bool)
        self.v_fix = np.zeros_like(self.v, dtype=bool)
        self.w_fix = np.zeros_like(self.w, dtype=bool)
        self.u_fix_val = np.zeros_like(self.u)
        self.v_fix_val = np.zeros_like(self.v)
        self.w_fix_val = np.zeros_like(self.w)
        self.u_drive = np.zeros_like(self.u, dtype=bool)
        self.v_drive = np.zeros_like(self.v, dtype=bool)
        self.w_drive = np.zeros_like(self.w, dtype=bool)
        self.u_drive_val = np.zeros_like(self.u)
        self.v_drive_val = np.zeros_like(self.v)
        self.w_drive_val = np.zeros_like(self.w)
        self.drive_alpha = 0.7
        self.drive_power = 0.0  # W, updated each step
        self.lid_U = None  # moving-lid velocity at y=Ly (cavity validation)
        self.scalar_drift = 0.0  # pre-correction scalar mass drift (per step)

        # coordinates of face points and centers
        xc = (np.arange(Nx) + 0.5) * self.hx
        yc = (np.arange(Ny) + 0.5) * self.hy
        zc = (np.arange(Nz) + 0.5) * self.hz
        xf = np.arange(self.u.shape[0]) * self.hx
        yf = np.arange(self.v.shape[1]) * self.hy
        zf = np.arange(self.w.shape[2]) * self.hz
        self.Xc, self.Yc, self.Zc = np.meshgrid(xc, yc, zc, indexing="ij")
        self.Xu, self.Yu, self.Zu = np.meshgrid(xf, yc, zc, indexing="ij")
        self.Xv, self.Yv, self.Zv = np.meshgrid(xc, yf, zc, indexing="ij")
        self.Xw, self.Yw, self.Zw = np.meshgrid(xc, yc, zf, indexing="ij")
        self.org_u = (0.0, 0.5 * self.hy, 0.5 * self.hz)
        self.org_v = (0.5 * self.hx, 0.0, 0.5 * self.hz)
        self.org_w = (0.5 * self.hx, 0.5 * self.hy, 0.0)
        self.org_c = (0.5 * self.hx, 0.5 * self.hy, 0.5 * self.hz)

        # red/black masks for SOR
        ii, jj, kk = np.meshgrid(np.arange(Nx), np.arange(Ny), np.arange(Nz),
                                 indexing="ij")
        self.red = ((ii + jj + kk) % 2 == 0)
        self._poisson_coeffs = None
        self._direct_lu = None
        self._direct_pin = None
        self.t = 0.0
        self.nsteps = 0

    # ------------------------------------------------------------------ setup
    def build_face_masks(self):
        """Classify faces from the solid mask (wall axes). Periodic axes:
        all faces active. Call after setting self.solid."""
        fluid = ~self.solid
        # u-faces: between cell i-1 and i along x
        if self.periodic[0]:
            self.u_fix[:] = False
        else:
            left = np.zeros_like(self.u, dtype=bool)
            right = np.zeros_like(self.u, dtype=bool)
            left[1:, :, :] = fluid
            right[:-1, :, :] = fluid
            self.u_fix = left ^ right  # exactly one fluid neighbor -> boundary face
        if self.periodic[1]:
            self.v_fix[:] = False
        else:
            left = np.zeros_like(self.v, dtype=bool)
            right = np.zeros_like(self.v, dtype=bool)
            left[:, 1:, :] = fluid
            right[:, :-1, :] = fluid
            self.v_fix = left ^ right
        if self.periodic[2]:
            self.w_fix[:] = False
        else:
            left = np.zeros_like(self.w, dtype=bool)
            right = np.zeros_like(self.w, dtype=bool)
            left[:, :, 1:] = fluid
            right[:, :, :-1] = fluid
            self.w_fix = left ^ right
        self._poisson_coeffs = None  # invalidate
        self._direct_lu = None

    def _face_active(self, comp):
        """Boolean array: face is active (pressure-corrected)."""
        if comp == "u":
            if self.periodic[0]:
                return np.ones_like(self.u, dtype=bool)
            act = np.zeros_like(self.u, dtype=bool)
            act[1:-1] = (~self.solid[:-1]) & (~self.solid[1:])
            return act
        if comp == "v":
            if self.periodic[1]:
                return np.ones_like(self.v, dtype=bool)
            act = np.zeros_like(self.v, dtype=bool)
            act[:, 1:-1] = (~self.solid[:, :-1]) & (~self.solid[:, 1:])
            return act
        if self.periodic[2]:
            return np.ones_like(self.w, dtype=bool)
        act = np.zeros_like(self.w, dtype=bool)
        act[:, :, 1:-1] = (~self.solid[:, :, :-1]) & (~self.solid[:, :, 1:])
        return act

    def _build_poisson_coeffs(self):
        """Per-cell neighbor coefficients for the pressure Laplacian."""
        ax, ay, az = 1 / self.hx**2, 1 / self.hy**2, 1 / self.hz**2
        shape = (self.Nx, self.Ny, self.Nz)
        cxm = np.zeros(shape); cxp = np.zeros(shape)
        cym = np.zeros(shape); cyp = np.zeros(shape)
        czm = np.zeros(shape); czp = np.zeros(shape)
        au = self._face_active("u")
        av = self._face_active("v")
        aw = self._face_active("w")
        if self.periodic[0]:
            cxm[:] = ax; cxp[:] = ax
        else:
            cxm[1:] = np.where(au[1:-1], ax, 0.0)
            cxp[:-1] = np.where(au[1:-1], ax, 0.0)
        if self.periodic[1]:
            cym[:] = ay; cyp[:] = ay
        else:
            cym[:, 1:] = np.where(av[:, 1:-1], ay, 0.0)
            cyp[:, :-1] = np.where(av[:, 1:-1], ay, 0.0)
        if self.periodic[2]:
            czm[:] = az; czp[:] = az
        else:
            czm[:, :, 1:] = np.where(aw[:, :, 1:-1], az, 0.0)
            czp[:, :, :-1] = np.where(aw[:, :, 1:-1], az, 0.0)
        diag = cxm + cxp + cym + cyp + czm + czp
        self._poisson_coeffs = (cxm, cxp, cym, cyp, czm, czp, diag)

    # ------------------------------------------------------------- kinematics
    def _face_pair(self, arr, axis):
        """(minus, plus) face values bounding each cell along axis."""
        if self.periodic[axis]:
            return arr, np.roll(arr, -1, axis=axis)
        sl_m = [slice(None)] * 3; sl_p = [slice(None)] * 3
        sl_m[axis] = slice(0, -1); sl_p[axis] = slice(1, None)
        return arr[tuple(sl_m)], arr[tuple(sl_p)]

    def divergence(self):
        um, up = self._face_pair(self.u, 0)
        vm, vp = self._face_pair(self.v, 1)
        wm, wp = self._face_pair(self.w, 2)
        return ((up - um) / self.hx + (vp - vm) / self.hy + (wp - wm) / self.hz)

    def center_velocity(self):
        um, up = self._face_pair(self.u, 0)
        vm, vp = self._face_pair(self.v, 1)
        wm, wp = self._face_pair(self.w, 2)
        return 0.5 * (um + up), 0.5 * (vm + vp), 0.5 * (wm + wp)

    def kinetic_energy(self):
        uc, vc, wc = self.center_velocity()
        ke = 0.5 * (uc**2 + vc**2 + wc**2)
        return float(ke[~self.solid].mean()) if (~self.solid).any() else 0.0

    def max_divergence(self):
        d = self.divergence()
        return float(np.abs(d[~self.solid]).max()) if (~self.solid).any() else 0.0

    def strain_rate(self):
        """gamma_dot = sqrt(2 D:D) at cell centers."""
        uc, vc, wc = self.center_velocity()
        grads = {}
        for name, arr in (("u", uc), ("v", vc), ("w", wc)):
            for ax in range(3):
                plus = _shift(arr, ax, +1, self.periodic[ax])
                minus = _shift(arr, ax, -1, self.periodic[ax])
                grads[(name, ax)] = (plus - minus) / (2 * self.h[ax])
        Dxx, Dyy, Dzz = grads[("u", 0)], grads[("v", 1)], grads[("w", 2)]
        Dxy = 0.5 * (grads[("u", 1)] + grads[("v", 0)])
        Dxz = 0.5 * (grads[("u", 2)] + grads[("w", 0)])
        Dyz = 0.5 * (grads[("v", 2)] + grads[("w", 1)])
        return np.sqrt(2.0 * (Dxx**2 + Dyy**2 + Dzz**2
                              + 2 * (Dxy**2 + Dxz**2 + Dyz**2)))

    def update_viscosity(self, rheo, mu_water=None, use_smagorinsky=True,
                         gamma_floor=1e-3):
        """mu_c = log-mixed mu(gamma_dot, c); nu_t from Smagorinsky.
        gamma_dot is floored at gamma_floor before evaluating the rheology:
        power-law/Bingham apparent viscosities are singular at zero shear
        (mu -> inf), which is unphysical outside their fitted window and
        would collapse the explicit-diffusion time step in quiet cells."""
        gamma = self.strain_rate()
        mu_conc = ph.apparent_viscosity(np.maximum(gamma, gamma_floor), rheo)
        if mu_water is not None:
            cc = np.clip(self.c, 0.0, 1.0)
            self.mu_c = np.exp(cc * np.log(np.maximum(mu_conc, 1e-12))
                               + (1 - cc) * np.log(mu_water))
        else:
            self.mu_c = mu_conc
        self.nu_t = (self.Cs * self.Delta) ** 2 * gamma if use_smagorinsky \
            else np.zeros_like(gamma)
        return gamma

    def _nu_faces(self, comp):
        """Total kinematic viscosity at faces of component comp."""
        nu_c = self.mu_c / self.rho + self.nu_t
        if comp == "u":
            if self.periodic[0]:
                return 0.5 * (nu_c + np.roll(nu_c, 1, axis=0))
            out = np.empty_like(self.u)
            out[1:-1] = 0.5 * (nu_c[:-1] + nu_c[1:])
            out[0] = nu_c[0]; out[-1] = nu_c[-1]
            return out
        if comp == "v":
            if self.periodic[1]:
                return 0.5 * (nu_c + np.roll(nu_c, 1, axis=1))
            out = np.empty_like(self.v)
            out[:, 1:-1] = 0.5 * (nu_c[:, :-1] + nu_c[:, 1:])
            out[:, 0] = nu_c[:, 0]; out[:, -1] = nu_c[:, -1]
            return out
        if self.periodic[2]:
            return 0.5 * (nu_c + np.roll(nu_c, 1, axis=2))
        out = np.empty_like(self.w)
        out[:, :, 1:-1] = 0.5 * (nu_c[:, :, :-1] + nu_c[:, :, 1:])
        out[:, :, 0] = nu_c[:, :, 0]; out[:, :, -1] = nu_c[:, :, -1]
        return out

    def _laplacian(self, arr):
        lap = np.zeros_like(arr)
        for ax in range(3):
            plus = _shift(arr, ax, +1, self.periodic[ax])
            minus = _shift(arr, ax, -1, self.periodic[ax])
            lap += (plus - 2 * arr + minus) / self.h[ax] ** 2
        return lap

    # ------------------------------------------------------------------- BCs
    def _apply_fixed(self):
        self.u[self.u_fix] = self.u_fix_val[self.u_fix]
        self.v[self.v_fix] = self.v_fix_val[self.v_fix]
        self.w[self.w_fix] = self.w_fix_val[self.w_fix]
        # dead faces (inside solid / solid-solid): zero
        if not self.periodic[0]:
            dead = ~self._face_active("u") & ~self.u_fix
            self.u[dead] = 0.0
        if not self.periodic[1]:
            dead = ~self._face_active("v") & ~self.v_fix
            self.v[dead] = 0.0
        if not self.periodic[2]:
            dead = ~self._face_active("w") & ~self.w_fix
            self.w[dead] = 0.0

    def _apply_drive(self, dt):
        a = self.drive_alpha
        vol = self.hx * self.hy * self.hz
        power = 0.0
        for arr, mask, val in ((self.u, self.u_drive, self.u_drive_val),
                               (self.v, self.v_drive, self.v_drive_val),
                               (self.w, self.w_drive, self.w_drive_val)):
            if mask.any():
                delta = a * (val[mask] - arr[mask])
                arr[mask] += delta
                power += float(np.sum(self.rho * delta / dt * val[mask]) * vol)
        self.drive_power = power

    # ------------------------------------------------------------------ steps
    def _sl_velocity(self, fields, vel, dt, return_minmax=False):
        """One semi-Lagrangian pass: advect `fields` (fu, fv, fw) by velocity
        `vel` (u, v, w) over dt (signed). Returns advected fields, and
        optionally donor-corner (min, max) per component for limiting."""
        per = self.periodic
        L = (self.Lx, self.Ly, self.Lz)
        fu, fv, fw = fields
        u, v, w = vel

        def depart(X, Y, Z, uu, vv, ww):
            xd = X - dt * uu; yd = Y - dt * vv; zd = Z - dt * ww
            if per[0]: xd = np.mod(xd, L[0])
            if per[1]: yd = np.mod(yd, L[1])
            if per[2]: zd = np.mod(zd, L[2])
            return xd, yd, zd

        out = []
        bounds = []
        # u-faces
        vv = _sample(v, self.Xu, self.Yu, self.Zu, self.org_v, self.h, per)
        ww = _sample(w, self.Xu, self.Yu, self.Zu, self.org_w, self.h, per)
        xd, yd, zd = depart(self.Xu, self.Yu, self.Zu, u, vv, ww)
        r = _sample(fu, xd, yd, zd, self.org_u, self.h, per, return_minmax)
        out.append(r[0] if return_minmax else r)
        if return_minmax: bounds.append((r[1], r[2]))
        # v-faces
        uu = _sample(u, self.Xv, self.Yv, self.Zv, self.org_u, self.h, per)
        ww = _sample(w, self.Xv, self.Yv, self.Zv, self.org_w, self.h, per)
        xd, yd, zd = depart(self.Xv, self.Yv, self.Zv, uu, v, ww)
        r = _sample(fv, xd, yd, zd, self.org_v, self.h, per, return_minmax)
        out.append(r[0] if return_minmax else r)
        if return_minmax: bounds.append((r[1], r[2]))
        # w-faces
        uu = _sample(u, self.Xw, self.Yw, self.Zw, self.org_u, self.h, per)
        vv = _sample(v, self.Xw, self.Yw, self.Zw, self.org_v, self.h, per)
        xd, yd, zd = depart(self.Xw, self.Yw, self.Zw, uu, vv, w)
        r = _sample(fw, xd, yd, zd, self.org_w, self.h, per, return_minmax)
        out.append(r[0] if return_minmax else r)
        if return_minmax: bounds.append((r[1], r[2]))
        return (out, bounds) if return_minmax else out

    def _advect(self, dt):
        """MacCormack advection (2nd-order, limited): forward SL, backward SL,
        error correction, clamp to donor-corner bounds."""
        vel = (self.u, self.v, self.w)
        fwd, bounds = self._sl_velocity(vel, vel, dt, return_minmax=True)
        bwd = self._sl_velocity(tuple(fwd), vel, -dt)
        corrected = []
        for i in range(3):
            val = fwd[i] + 0.5 * (vel[i] - bwd[i])
            lo, hi = bounds[i]
            corrected.append(np.clip(val, lo, hi))
        self.u, self.v, self.w = corrected

    def _tangential_ghost_corr(self, arr, comp_axis):
        """Correction to the edge-pad Laplacian for no-slip tangential BCs at
        domain walls. Edge-pad gives a slip (zero-gradient) wall; the correct
        ghost value is 2*u_wall - u_interior, so the correction at a
        wall-adjacent slice is (2*u_wall - 2*u_interior)/h^2. u_wall = 0
        except the moving lid (u-component at y=Ly)."""
        corr = np.zeros_like(arr)
        for ax in range(3):
            if ax == comp_axis or self.periodic[ax]:
                continue
            h2 = self.h[ax] ** 2
            sl_lo = [slice(None)] * 3; sl_lo[ax] = 0
            sl_hi = [slice(None)] * 3; sl_hi[ax] = -1
            corr[tuple(sl_lo)] += (-2.0 * arr[tuple(sl_lo)]) / h2
            u_wall = self.lid_U if (comp_axis == 0 and ax == 1
                                    and self.lid_U is not None) else 0.0
            corr[tuple(sl_hi)] += (2.0 * u_wall - 2.0 * arr[tuple(sl_hi)]) / h2
        return corr

    def _diffuse(self, dt):
        lap_u = self._laplacian(self.u) + self._tangential_ghost_corr(self.u, 0)
        lap_v = self._laplacian(self.v) + self._tangential_ghost_corr(self.v, 1)
        lap_w = self._laplacian(self.w) + self._tangential_ghost_corr(self.w, 2)
        self.u = self.u + dt * self._nu_faces("u") * lap_u
        self.v = self.v + dt * self._nu_faces("v") * lap_v
        self.w = self.w + dt * self._nu_faces("w") * lap_w

    def _build_direct(self):
        """Sparse LU factorization of the pressure Laplacian (geometry is
        fixed, so factorize once and reuse). One fluid cell is pinned
        (p = 0) to remove the constant nullspace of the pure-Neumann
        problem; solid rows are identity. Returns False if unavailable."""
        if not _HAVE_SCIPY:
            return False
        if self._poisson_coeffs is None:
            self._build_poisson_coeffs()
        cxm, cxp, cym, cyp, czm, czp, diag = self._poisson_coeffs
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        idx = np.arange(Nx * Ny * Nz).reshape(Nx, Ny, Nz)
        rows, cols, vals = [], [], []

        def add(coeff, shifted):
            m = coeff > 0
            rows.append(idx[m]); cols.append(shifted[m]); vals.append(-coeff[m])

        # rolled neighbor indices are correct wherever coeff > 0: for wall
        # axes coeff vanishes at boundaries; for periodic axes wrap is right
        add(cxm, np.roll(idx, 1, axis=0)); add(cxp, np.roll(idx, -1, axis=0))
        add(cym, np.roll(idx, 1, axis=1)); add(cyp, np.roll(idx, -1, axis=1))
        add(czm, np.roll(idx, 1, axis=2)); add(czp, np.roll(idx, -1, axis=2))
        rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
        A = _sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(Nx * Ny * Nz,) * 2).tolil()
        for i in idx[self.solid]:
            A.rows[i] = [i]; A.data[i] = [1.0]
        fluid_idx = idx[~self.solid]
        if fluid_idx.size == 0:
            return False
        self._direct_pin = int(fluid_idx[0])
        A.rows[self._direct_pin] = [self._direct_pin]
        A.data[self._direct_pin] = [1.0]
        try:
            self._direct_lu = _spla.splu(A.tocsc())
        except Exception:
            self._direct_lu = None
            return False
        return True

    def _poisson_direct(self, rhs):
        """Solve diag*p - sum(c_nb p_nb) = -rhs exactly via cached LU."""
        b = (-rhs).ravel().copy()
        b[self.solid.ravel()] = 0.0
        b[self._direct_pin] = 0.0
        self.p = self._direct_lu.solve(b).reshape(self.Nx, self.Ny, self.Nz)
        return 0.0

    def _poisson(self, rhs, omega=1.8, tol=1e-6, max_iter=800):
        # Direct sparse solve when scipy is available (exact, ~10 ms);
        # red-black SOR otherwise. SOR converges very slowly on tall
        # pure-Neumann domains (hits the iteration cap), hence the direct
        # path is the default for tank-sized grids.
        if self._direct_lu is None and _HAVE_SCIPY:
            self._build_direct()
        if self._direct_lu is not None:
            return self._poisson_direct(rhs)
        if self._poisson_coeffs is None:
            self._build_poisson_coeffs()
        cxm, cxp, cym, cyp, czm, czp, diag = self._poisson_coeffs
        fluid = ~self.solid
        p = self.p
        p_scale = max(1.0, float(np.abs(p[fluid]).max()) if fluid.any() else 1.0)
        inv_diag = np.where(diag > 0, 1.0 / np.where(diag > 0, diag, 1.0), 0.0)
        for _ in range(max_iter):
            max_upd = 0.0
            for mask in (self.red, ~self.red):
                pp = p
                for ax in range(3):
                    pw = [(0, 0)] * 3
                    pw[ax] = (1, 1)
                    pp = np.pad(pp, pw, mode="wrap" if self.periodic[ax] else "edge")
                p_new = (cxm * pp[:-2, 1:-1, 1:-1] + cxp * pp[2:, 1:-1, 1:-1]
                         + cym * pp[1:-1, :-2, 1:-1] + cyp * pp[1:-1, 2:, 1:-1]
                         + czm * pp[1:-1, 1:-1, :-2] + czp * pp[1:-1, 1:-1, 2:]
                         - rhs) * inv_diag
                upd = np.where(fluid & mask, omega * (p_new - p), 0.0)
                p = p + upd
                max_upd = max(max_upd, float(np.abs(upd).max()))
            if max_upd < tol * p_scale:
                break
        if all(self.periodic):
            p = p - p.mean()
        self.p = p
        return max_upd

    def _correct(self, dt):
        fac = dt / self.rho
        p = self.p
        # u faces
        if self.periodic[0]:
            self.u -= fac * (p - np.roll(p, 1, axis=0)) / self.hx
        else:
            self.u[1:-1] -= fac * (p[1:] - p[:-1]) / self.hx
        if self.periodic[1]:
            self.v -= fac * (p - np.roll(p, 1, axis=1)) / self.hy
        else:
            self.v[:, 1:-1] -= fac * (p[:, 1:] - p[:, :-1]) / self.hy
        if self.periodic[2]:
            self.w -= fac * (p - np.roll(p, 1, axis=2)) / self.hz
        else:
            self.w[:, :, 1:-1] -= fac * (p[:, :, 1:] - p[:, :, :-1]) / self.hz

    def _fill_solid_scalar(self):
        """Extrapolate c into solid cells from fluid neighbors (so that
        semi-Lagrangian departure points landing in a solid cell sample a
        physical value instead of an artificial 0 — a spurious mass sink).

        Iterative front propagation: filled cells become sources for the
        next pass, so the fill reaches solid cells at any depth. (The
        previous version weighted only by the solid mask, so solid cells
        not adjacent to fluid were never filled and stayed at c = 0 —
        52% of solid cells in the tank geometry — draining near-wall
        fluid cells toward 0 every step.)"""
        if not self.solid.any():
            return
        c = self.c
        known = ~self.solid
        for _ in range(max(c.shape) + 2):
            if known.all():
                break
            acc = np.zeros_like(c)
            cnt = np.zeros_like(c)
            for ax in range(3):
                for d in (+1, -1):
                    nb_c = _shift(c, ax, d, self.periodic[ax])
                    nb_k = _shift(known.astype(float), ax, d, self.periodic[ax])
                    acc += nb_k * nb_c
                    cnt += nb_k
            fill = (~known) & (cnt > 0)
            if not fill.any():
                break
            c[fill] = acc[fill] / cnt[fill]
            known[fill] = True
        self.c = c

    def _advect_scalar(self, dt):
        """MacCormack scalar advection with center velocities."""
        self._fill_solid_scalar()
        uc, vc, wc = self.center_velocity()

        def sl(c_in, sign):
            xd = self.Xc - sign * dt * uc
            yd = self.Yc - sign * dt * vc
            zd = self.Zc - sign * dt * wc
            if self.periodic[0]: xd = np.mod(xd, self.Lx)
            if self.periodic[1]: yd = np.mod(yd, self.Ly)
            if self.periodic[2]: zd = np.mod(zd, self.Lz)
            return _sample(c_in, xd, yd, zd, self.org_c, self.h,
                           self.periodic, return_minmax=(sign > 0))

        c_fwd, lo, hi = sl(self.c, +1)
        c_bwd = sl(c_fwd, -1)
        self.c = np.clip(c_fwd + 0.5 * (self.c - c_bwd), lo, hi)

    def _diffuse_scalar(self, dt, D_m):
        D_c = D_m + self.nu_t / self.Sc_t
        # flux form with face-averaged D, no flux into solid cells
        lap = np.zeros_like(self.c)
        for ax in range(3):
            plus = _shift(self.c, ax, +1, self.periodic[ax])
            minus = _shift(self.c, ax, -1, self.periodic[ax])
            Dp = 0.5 * (D_c + _shift(D_c, ax, +1, self.periodic[ax]))
            Dm = 0.5 * (D_c + _shift(D_c, ax, -1, self.periodic[ax]))
            if not self.periodic[ax]:
                solid_p = _shift(self.solid.astype(float), ax, +1, False) > 0.5
                solid_m = _shift(self.solid.astype(float), ax, -1, False) > 0.5
                Dp = np.where(solid_p, 0.0, Dp)
                Dm = np.where(solid_m, 0.0, Dm)
            lap += (Dp * (plus - self.c) - Dm * (self.c - minus)) / self.h[ax] ** 2
        self.c = self.c + dt * lap

    def suggest_dt(self, cfl=0.5):
        umax = max(float(np.abs(self.u).max()), float(np.abs(self.v).max()),
                   float(np.abs(self.w).max()), 1e-12)
        # include drive targets so the first step (field still zero) is sane
        for arr, mask in ((self.u_drive_val, self.u_drive),
                          (self.v_drive_val, self.v_drive),
                          (self.w_drive_val, self.w_drive)):
            if mask.any():
                umax = max(umax, float(np.abs(arr[mask]).max()))
        nu_max = float((self.mu_c / self.rho + self.nu_t).max())
        dt_diff = 1.0 / (2 * nu_max * sum(1 / hh**2 for hh in self.h)) if nu_max > 0 else np.inf
        dt_cfl = cfl * min(self.h) / umax
        return float(min(dt_diff, dt_cfl, 0.5))

    def step(self, dt, rheo, mu_water=None, use_smagorinsky=True,
             D_m=0.0, advect_scalar=True, poisson_tol=1e-6,
             scalar_mass_target=None):
        self.update_viscosity(rheo, mu_water, use_smagorinsky)
        self._advect(dt)
        self._diffuse(dt)
        self._apply_fixed()
        self._apply_drive(dt)
        div = self.divergence()
        self._poisson((self.rho / dt) * div, tol=poisson_tol)
        self._correct(dt)
        self._apply_fixed()
        if advect_scalar:
            self._advect_scalar(dt)
            if D_m > 0 or use_smagorinsky:
                self._diffuse_scalar(dt, D_m)
            # c is a mass fraction: enforce physical bounds (the rescale
            # below can otherwise amplify peaks past 1 in a feedback loop)
            fluid = ~self.solid
            self.c[fluid] = np.clip(self.c[fluid], 0.0, 1.0)
            if scalar_mass_target is not None:
                # global rescale to exact conservation (SL is not conservative);
                # pre-correction drift is recorded for honest reporting
                m_now = float(self.c[fluid].sum())
                self.scalar_drift = m_now / scalar_mass_target - 1.0 \
                    if scalar_mass_target > 0 else 0.0
                if m_now > 0:
                    self.c[fluid] *= scalar_mass_target / m_now
                    self.c[fluid] = np.clip(self.c[fluid], 0.0, 1.0)
        self.t += dt
        self.nsteps += 1

    def run(self, t_end, dt, rheo, mu_water=None, use_smagorinsky=True,
            D_m=0.0, advect_scalar=True, callback=None, poisson_tol=1e-6,
            scalar_mass_target=None):
        while self.t < t_end - 1e-12:
            h = min(dt, t_end - self.t)
            self.step(h, rheo, mu_water, use_smagorinsky, D_m,
                      advect_scalar, poisson_tol, scalar_mass_target)
            if callback is not None:
                callback(self)
        return self
