"""Figures and numerical illustrations for the threshold of the quadratic family.

All angular integrals use Gauss-Legendre nodes after the substitution
theta = mid + half*sin(phi), which removes the square root behaviour at the
ends of the interval {A < u}.  Output: PDF figures and numbers.txt.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "font.size": 9, "pdf.fonttype": 42})
XG, WG = np.polynomial.legendre.leggauss(1200)
PHI, WPHI = XG * math.pi / 2, WG * math.pi / 2
out = open("numbers.txt", "w", encoding="utf-8", buffering=1)


def say(*args):
    line = " ".join(str(x) for x in args)
    print(line)
    out.write(line + "\n")


class Family:
    def __init__(self, a):
        self.a, self.K, self.th0 = a, 1 + a * a, math.atan(a)
        th = (math.pi / 2) * np.sin(PHI)
        wt = WPHI * (math.pi / 2) * np.cos(PHI)
        om = np.exp(-2 * a * (th - self.th0)) / self.K
        A = self.A(th)
        self.b = 2 / math.pi * np.sum(wt * np.exp(-2 * A))
        self.cs = 2 * self.K / math.pi * np.sum(wt * om)
        self.ds = 2 * self.K / math.pi * np.sum(wt * om * (math.log(2) - A))
        self.beta = 2 * (math.sinh(math.pi * a) / (math.pi * a)) ** 2
        self.C = 4 * self.b * self.ds - 2 * self.b * self.cs * math.log(
            2 * math.sqrt(self.b / self.cs))

    def A(self, th):
        return -np.log(np.cos(th) / math.cos(self.th0)) - self.a * (th - self.th0)

    def interval(self, u):
        if u > 14:
            return -math.pi / 2, math.pi / 2
        g = lambda th: float(self.A(th)) - u
        e = 1e-9
        return (brentq(g, -math.pi / 2 + e, self.th0, xtol=1e-15),
                brentq(g, self.th0, math.pi / 2 - e, xtol=1e-15))

    def EQ(self, u):
        """The functions E and Q of the normalized first variation."""
        a, K = self.a, self.K
        lo, hi = self.interval(u)
        th = (lo + hi) / 2 + (hi - lo) / 2 * np.sin(PHI)
        wt = WPHI * (hi - lo) / 2 * np.cos(PHI)
        A = self.A(th)
        d = np.maximum(u - A, 0.0)
        S = np.sqrt(-np.expm1(-2 * d))
        J = d + np.log1p(S)
        c2 = np.cos(th) ** 2
        om = np.exp(-2 * a * (th - self.th0)) / K
        h = math.exp(-2 * u)
        F = 2 / math.pi * np.sum(wt * c2 * S)
        P = 2 * a * h / math.pi * np.sum(wt * om * J)
        W = np.sum(wt * np.exp(-2 * A) * S)
        E = K * P / (a * F + P)
        return E, 2 * a * W / (math.pi * h * (a * F + P)) + 1 - E, 2 * math.pi * (a * F + P)

    def m(self, z):
        f = lambda u: self.EQ(u)[0] + z * self.EQ(u)[1]
        T = math.log(1 / z)
        top = (T + math.log(T)) / 4
        us = np.linspace(max(0.05, top - 3), top + 3, 60)
        k = int(np.argmin([f(u) for u in us]))
        r = minimize_scalar(f, bounds=(us[max(k - 1, 0)], us[min(k + 1, len(us) - 1)]),
                            method="bounded", options={"xatol": 1e-10})
        return r.fun, r.x


def finish(fig, name):
    fig.savefig(name, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------- constants
for a in (0.5, 1.0):
    f = Family(a)
    say(f"a={a}: b*c_* = {f.b*f.cs:.10f}, 2(sinh(pi a)/(pi a))^2 = {f.beta:.10f}, C = {f.C:.6f}")
    e0, q0, _ = f.EQ(1e-5)
    say(f"   near level 0: E = {e0:.6f} (K/2 = {f.K/2}), Q = {q0:.6f}")

fam = Family(0.5)
a = fam.a

# ---------------------------------------------------------------- figure 1
def V(X, Y, e=0.0, g=0.0, f=0.0):
    return ((1 + X) * (a * X - Y) + e * X * X,
            X + (0.5 + f) * X * X + a * Y * (1 + X) - 0.5 * Y * Y + g * X * Y)


fig, ax = plt.subplots(figsize=(5.0, 3.5))
for u in (0.03, 0.12, 0.3, 0.6, 1.0, 1.5):
    lo, hi = fam.interval(u)
    th = (lo + hi) / 2 + (hi - lo) / 2 * np.sin(np.linspace(-math.pi / 2, math.pi / 2, 1500))
    J = np.arccosh(np.exp(np.maximum(u - fam.A(th), 0)))
    for sgn in (1, -1):
        X = -1 - np.exp(sgn * 2 * J)
        ax.plot(X, X * np.tan(th), color="0.25", lw=0.8)
sol = solve_ivp(lambda s, p: V(*p), (0, 11.5), [0.02, 0.0], rtol=1e-9, atol=1e-11, max_step=0.02)
keep = np.hypot(sol.y[0], sol.y[1]) < 9
ax.plot(sol.y[0][keep], sol.y[1][keep], color="k", lw=1.4)
ax.axvline(-1, color="k", ls="--", lw=1)
ax.plot([0, -2], [0, -2 * a], "ko", ms=3)
ax.text(0.12, -0.35, "$R$"); ax.text(-2.32, -0.85, "$L$"); ax.text(-0.93, 2.6, "$X=-1$")
ax.set_xlim(-6, 3); ax.set_ylim(-5, 3.2)
ax.set_xlabel("$X$"); ax.set_ylabel("$Y$")
finish(fig, "fig_portrait.pdf")

# ---------------------------------------------------------------- figure 2
fig, ax = plt.subplots(figsize=(5.0, 2.7))
l, t = np.meshgrid(np.linspace(-6, 6, 500), np.linspace(-math.pi / 2 + 1e-3, math.pi / 2 - 1e-3, 400))
I = fam.A(t) + np.log(np.cosh(l / 2))
ax.contourf(l, t, I, levels=[0.1, 1.5], colors=["0.88"])
ax.contour(l, t, I, levels=[0.1, 0.4, 0.8, 1.5, 2.2], colors="0.25", linewidths=0.8)
ax.plot([0], [fam.th0], "ko", ms=3)
ax.plot([0, 0], [fam.th0, math.pi / 2], color="k", lw=2)
ax.text(0.12, 1.2, r"$l=0,\ \theta>\theta_0$")
ax.set_xlabel("$l$"); ax.set_ylabel(r"$\theta$"); ax.set_ylim(-math.pi / 2, math.pi / 2)
finish(fig, "fig_strip.pdf")

# ---------------------------------------------------------------- figure 3
fig, ax = plt.subplots(figsize=(5.0, 3.0))
us = np.linspace(0.01, 5, 260)
EQ = np.array([fam.EQ(u)[:2] for u in us])
ax.plot(us, EQ[:, 0], "k:", lw=1.2, label="$E(u)$")
for z, ls in ((1e-2, "-"), (1e-3, "--"), (1e-4, "-.")):
    ax.plot(us, EQ[:, 0] + z * EQ[:, 1], "k", ls=ls, lw=1.1, label=f"$z=10^{{{round(math.log10(z))}}}$")
    mz, uz = fam.m(z)
    ax.plot([uz], [mz], "ko", ms=3)
    say(f"a=0.5 z={z:g}: minimum m(z)={mz:.6f} at u={uz:.4f}")
ax.axhline(1 / 8, color="0.5", lw=0.8)
ax.set_ylim(0, 0.75); ax.set_xlabel("$u$"); ax.set_ylabel("$E(u)+zQ(u)$"); ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02))
finish(fig, "fig_minimum.pdf")

# ---------------------------------------------------------------- figure 4
fig, ax = plt.subplots(figsize=(5.0, 2.8))
zs = np.linspace(1e-6, 4e-4, 50)
D = np.array([1 - fam.m(z)[0] for z in zs])
ax.plot(zs * 1e4, D, "k", lw=1.2)
ax.fill_between(zs * 1e4, 0.875, np.maximum(D, 0.875), color="0.88")
ax.set_ylim(0.875, 1.0); ax.set_xlim(0, 4)
ax.text(1.0, 0.898, "at least three limit cycles"); ax.text(1.9, 0.975, "one periodic orbit")
ax.text(2.9, 0.917, "$D_*(z)$")
ax.set_xlabel(r"$10^4 z$"); ax.set_ylabel("$D$")
finish(fig, "fig_threshold.pdf")

# ---------------------------------------------------------------- figure 5
fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.7))
ks = np.array([4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256])
G = lambda z: fam.m(z)[0] ** 2 / z
rem = []
for k in ks:
    z = 10.0 ** -int(k)
    T = math.log(1 / z)
    rem.append(G(z) - fam.beta * (T + math.log(T)))
axs[0].plot(ks, rem, "ko-", ms=3, lw=0.8); axs[0].axhline(fam.C, color="0.5", ls="--")
axs[0].set_xlabel(r"$\log_{10}(1/z)$")
axs[0].set_title(r"$m(z)^2/z-\beta(T+\log T)$", fontsize=9)
xs = np.exp(np.linspace(-2, 2, 21))
for k, ls in ((8, ":"), (32, "--"), (128, "-")):
    z = 10.0 ** -k
    d = np.array([(G(z) - G(x * z)) / fam.beta for x in xs])
    axs[1].plot(np.log(xs), d - np.log(xs), "k", ls=ls, lw=1.1, label=f"$z=10^{{-{k}}}$")
    say(f"z=1e-{k}: max |(G(z)-G(xz))/beta - log x| on [e^-2,e^2] = {np.max(np.abs(d-np.log(xs))):.5f}")
axs[1].set_xlabel(r"$\log x$"); axs[1].legend(frameon=False, fontsize=8)
axs[1].set_title(r"$\beta^{-1}(G(z)-G(xz))-\log x$", fontsize=9)
for k, r in zip(ks, rem):
    say(f"z=1e-{k}: m^2/z - beta(T+log T) = {r:.5f}  (limit {fam.C:.5f})")
finish(fig, "fig_recovery.pdf")

# ---------------------------------------------------------------- figure 6
z0 = 1e-2
D0 = 1 - fam.m(z0)[0] - 0.03


def displacement(u, tt, z=z0, D=D0):
    """Change of the level on the first return to l=0, theta>theta_0."""
    def W(s, p):
        l, th = p
        c, s_ = math.cos(th), math.sin(th)
        B = D * c * c + a * (1 - z) * s_ * c
        return [math.tan(th) - a - a * tt * z * (1 + math.exp(-l)), -math.tanh(l / 2) / 2 - tt * B]
    th = brentq(lambda q: float(fam.A(q)) - u, fam.th0, math.pi / 2 - 1e-9)
    ev = lambda s, p: p[0]
    ev.direction, ev.terminal = 1, False
    s = solve_ivp(W, (0, 60), [0.0, th], events=ev, rtol=1e-11, atol=1e-12, method="DOP853")
    ret = [(q, p[1]) for q, p in zip(s.t_events[0], s.y_events[0]) if q > 1e-3 and p[1] > fam.th0]
    return float(fam.A(ret[0][1])) - u


lev = np.linspace(0.05, 3.0, 40)
M = []
for u in lev:
    E, Q, Mf = fam.EQ(u)
    M.append(Mf * (D0 - 1 + E + z0 * Q))
fig, ax = plt.subplots(figsize=(5.0, 2.8))
ax.plot(lev, M, "k", lw=1.2, label="$M(u)$")
for tt, mk in ((1e-2, "s"), (1e-3, "o")):
    q = np.array([displacement(u, tt) / tt for u in lev[::3]])
    ax.plot(lev[::3], q, mk, ms=3.5, mfc="none", color="k", label=rf"$\Delta(u,t)/t,\ t=10^{{{round(math.log10(tt))}}}$")
    say(f"t={tt:g}: max |Delta/t - M| over sampled levels = {np.max(np.abs(q-np.array(M)[::3])):.5f}")
ax.axhline(0, color="0.5", lw=0.8); ax.set_xlabel("$u$"); ax.legend(frameon=False)
say(f"figure 6 data: a=0.5 z={z0} D={D0:.6f}")
finish(fig, "fig_displacement.pdf")
out.close()
