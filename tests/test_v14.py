"""Versión 1.4: mismos resultados que la 1.3 y ningún número leído del dispositivo durante el paso."""
import copy, math
import torch
from mzprotector import Protector


def amortiguar_13(ps, estado, kappa=4.0, beta_n=0.98):
    """Copia literal de la versión 1.3 (lee números en cada paso), como referencia."""
    ps = [p for p in ps if p.grad is not None]
    if not all(torch.isfinite(p.grad).all() for p in ps):
        estado["eventos_nan"] += 1
        for p in ps:
            torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
    norma2 = float(sum((p.grad.float() ** 2).sum() for p in ps))
    if not estado["n2"]:
        estado["n2"] = norma2
    f = 1.0 / math.sqrt(1.0 + norma2 / (kappa * estado["n2"] + 1e-30))
    if f < 0.7:
        estado["pasos_amortiguados"] += 1
    for p in ps:
        p.grad.mul_(f)
    estado["n2"] = beta_n * estado["n2"] + (1.0 - beta_n) * norma2 * f * f


def problema():
    torch.manual_seed(1)
    m = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.GELU(), torch.nn.Linear(64, 1))
    X = torch.randn(512, 8)
    return m, X, X.sum(1, keepdim=True).sin()


def pasos(m, X, y, opt, gancho=None, n=300):
    for i in range(n):
        opt.zero_grad()
        ((m(X) - y) ** 2).mean().backward()
        if i in (50, 120, 200):
            for p in m.parameters():
                p.grad.mul_(1e5)
        if i == 160:
            m[0].weight.grad[0, 0] = float("nan")
        if gancho:
            gancho(m)
        opt.step()


def test_igual_que_13():
    m, X, y = problema()
    m1, m2 = copy.deepcopy(m), copy.deepcopy(m)
    o1 = torch.optim.Adam(m1.parameters(), lr=3e-3); prot = Protector(o1)
    pasos(m1, X, y, o1)
    o2 = torch.optim.Adam(m2.parameters(), lr=3e-3)
    est = {"n2": None, "eventos_nan": 0, "pasos_amortiguados": 0}
    pasos(m2, X, y, o2, gancho=lambda mm: amortiguar_13(list(mm.parameters()), est))
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)
    d = prot.diagnostico()
    assert d["eventos_nan"] == est["eventos_nan"] == 1
    assert d["pasos_amortiguados"] == est["pasos_amortiguados"]
    assert abs(d["norma_tipica"] - math.sqrt(est["n2"])) < 1e-6 * math.sqrt(est["n2"]) + 1e-12


def test_no_lee_numeros_en_el_paso(monkeypatch):
    """Si el paso pidiera un número al dispositivo (item, float, bool...), en GPU obligaría a esperar."""
    m, X, y = problema()
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    prot = Protector(opt)
    opt.zero_grad(); ((m(X) - y) ** 2).mean().backward()
    m[0].weight.grad[0, 0] = float("nan")

    def prohibido(*a, **k):
        raise AssertionError("lectura de un número del dispositivo dentro del paso")
    for nombre in ("item", "__bool__", "__float__", "__int__", "tolist"):
        monkeypatch.setattr(torch.Tensor, nombre, prohibido)
    prot._antes_del_paso(opt, (), {})          # solo la parte del Protector
    monkeypatch.undo()
    assert prot.diagnostico()["eventos_nan"] == 1
