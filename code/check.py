from fractions import Fraction as F
from itertools import product

def field(a, e, g, f, x, y):
    dx = (1 + x) * (a*x - y) + e*x*x
    dy = x + (F(1, 2) + f)*x*x + a*y*(1 + x) - y*y/2 + g*x*y
    return dx, dy

pairs = branches = controls = normal = gaps = 0
t = F(1, 1024)

for a, z, D, q, v in product(
    (F(3, 4), F(1), F(4, 3)),
    (F(1, 16), F(1, 256)),
    (F(7, 8), F(1)),
    (F(3, 2), F(3), F(17), F(257)),
    (F(-3), F(0), F(1, 2), F(1), F(4))
):
    e, g, f = a*t*z, a*t, t*D
    c2 = 1/(1 + v*v)
    sc = v*c2
    B = D*c2 + a*(1-z)*sc
    Bp = -2*D*sc + a*(1-z)*(1-v*v)*c2
    S = (q-1)/(q+1)
    ratio = (q+1)**2/(4*q)
    assert S*S == 1-1/ratio

    values = []
    for r in (q, 1/q):
        x = -1-r
        y = v*x
        dx, dy = field(a, e, g, f, x, y)
        dl = dx/((1+x)*(-x))
        dtheta = (x*dy-y*dx)/((x*x+y*y)*(-x))
        p = (r-1)/(r+1)
        variation = (p*dl/2 + (v-a)*dtheta)/t
        expected = -a*z*p*(1+1/r)/2 + (a-v)*B
        assert variation == expected
        values.append(variation)
        branches += 1

    direct = 2*sum(values)/S
    flux = 4*(a*z*ratio*S + (a-v)*B/S)
    assert direct == flux

    Sp = (a-v)*(1/S-S)
    reduced = (D*(a*c2+sc) + a*(1-z)*(a*sc-c2))*S
    assert (a-v)*B/S == reduced + Bp*S + B*Sp

    # Coefficients of 1 and J in the second angular primitive.
    # h*(c^2/w) is c^2/ratio on the reference oval.
    hw = c2/ratio
    Jp = (a-v)/S
    constant_part = sc*S - c2*Sp/2 + hw*Jp/2
    J_part = -a*hw
    assert constant_part == sc*S
    assert J_part == -a*c2/ratio

    missing_radial = 4*(a-v)*B/S
    assert direct - missing_radial == 4*a*z*ratio*S > 0
    controls += 1
    pairs += 1

for (a, root), x, y in product(
    ((F(3, 4), F(5, 4)),
     (F(4, 3), F(5, 3)),
     (F(5, 12), F(13, 12))),
    map(F, (-4, -2, -1, 0, 3)),
    map(F, (-3, -1, 0, 2))
):
    K = 1 + a*a
    assert root*root == K
    dx, dy = field(a, F(0), F(0), F(0), x, y)
    xi, eta = (a*x-y)/(2*root), (x+2)/2
    xi_prime = (a*dx-dy)/(2*K)
    eta_prime = dx/(2*root)
    assert xi_prime == eta + 2*(a/root)*xi*eta + xi*xi-eta*eta
    assert eta_prime == -xi + 2*xi*eta
    normal += 1

for k, v in product(
    (F(1, 2), F(1), F(11, 10), F(5, 3)),
    (F(1, 3), F(1, 2), F(1), F(2), F(3))
):
    objective = k*k*v + 1/v
    assert objective - 2*k == (k*v-1)**2/v
    assert objective >= 2*k
    assert k*k*(1/k) + 1/(1/k) == 2*k
    gaps += 1

assert (pairs, branches, controls, normal, gaps) == (240, 480, 240, 60, 20)
print("paired variation identities", pairs)
print("individual branch evaluations", branches)
print("omitted radial terms detected", controls)
print("reference normal forms", normal)
print("exact minimum gaps", gaps)
