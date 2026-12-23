import copy, math
import pytest
import torch
from mzprotector import Protector, proteger, AdamMZ

OPTIMIZADORES = {
    "Adam": lambda ps: torch.optim.Adam(ps, lr=1e-2),
    "AdamW": lambda ps: torch.optim.AdamW(ps, lr=1e-2),
    "SGD+momento": lambda ps: torch.optim.SGD(ps, lr=1e-2, momentum=0.9),
    "RMSprop": lambda ps: torch.optim.RMSprop(ps, lr=1e-3),
    "Adagrad": lambda ps: torch.optim.Adagrad(ps, lr=5e-2),
}


def problema():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    X = torch.randn(256, 4)
    return m, X, X.sum(1, keepdim=True)


def entrenar(opt, m, X, y, pasos=400, picos=(), nans=()):
    for i in range(pasos):
        opt.zero_grad()
        l = ((m(X) - y) ** 2).mean()
        l.backward()
        if i in picos:
            for p in m.parameters():
                p.grad.mul_(1e6)
        if i in nans:
            m[0].weight.grad[0, 0] = float("nan")
        opt.step()
    with torch.no_grad():
        return ((m(X) - y) ** 2).mean().item()


@pytest.mark.parametrize("nombre", OPTIMIZADORES)
def test_cualquier_optimizador(nombre):
    m, X, y = problema()
    m1 = copy.deepcopy(m); o1 = OPTIMIZADORES[nombre](m1.parameters())
    base_limpio = entrenar(o1, m1, X, y)
    m2 = copy.deepcopy(m); o2 = OPTIMIZADORES[nombre](m2.parameters()); prot = Protector(o2)
    prot_limpio = entrenar(o2, m2, X, y)
    m3 = copy.deepcopy(m); o3 = OPTIMIZADORES[nombre](m3.parameters())
    base_picos = entrenar(o3, m3, X, y, picos=(150, 250), nans=(200,))
    m4 = copy.deepcopy(m); o4 = OPTIMIZADORES[nombre](m4.parameters()); prot4 = Protector(o4)
    prot_picos = entrenar(o4, m4, X, y, picos=(150, 250), nans=(200,))
    print(f"{nombre:12s} limpio {base_limpio:.4f} / protegido {prot_limpio:.4f} | picos+NaN: solo {base_picos:.3g} / protegido {prot_picos:.4f}")
    assert prot_limpio < 2 * base_limpio + 0.02          # sin picos no estorba
    assert math.isfinite(prot_picos) and prot_picos < 2 * base_limpio + 0.05   # con picos sigue aprendiendo
    assert not math.isfinite(base_picos) or base_picos > prot_picos          # sin Protector, peor o roto
    assert prot4.diagnostico()["eventos_nan"] == 1


def test_igual_que_adammz():
    m, X, y = problema()
    m1 = copy.deepcopy(m); o1 = torch.optim.AdamW(m1.parameters(), lr=1e-2, weight_decay=0.01); Protector(o1)
    m2 = copy.deepcopy(m); o2 = AdamMZ(m2.parameters(), lr=1e-2, weight_decay=0.01)
    a = entrenar(o1, m1, X, y, pasos=100, picos=(50,), nans=(70,))
    b = entrenar(o2, m2, X, y, pasos=100, picos=(50,), nans=(70,))
    assert all(torch.equal(p, q) for p, q in zip(m1.parameters(), m2.parameters()))


def test_quitar_y_estado():
    m, X, y = problema()
    o = torch.optim.SGD(m.parameters(), lr=1e-2)
    p = proteger(o)
    entrenar(o, m, X, y, pasos=20)
    sd = p.state_dict()
    p.quitar()
    antes = p.estado["n2"]
    entrenar(o, m, X, y, pasos=5)
    assert p.estado["n2"] == antes                        # desenganchado: ya no actúa
    p2 = Protector(o); p2.load_state_dict(sd)
    assert p2.diagnostico() == p.diagnostico()
    assert "state" in o.state_dict()                      # el estado del optimizador no cambia de forma


def test_gradscaler():
    m, X, y = problema()
    o = torch.optim.Adam(m.parameters(), lr=1e-2)
    prot = Protector(o)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0 ** 8)
    for i in range(100):
        o.zero_grad()
        scaler.scale(((m(X) - y) ** 2).mean()).backward()
        if i == 50:
            for q in m.parameters():
                q.grad.mul_(1e6)
        scaler.step(o)
        scaler.update()
    assert all(torch.isfinite(q).all() for q in m.parameters())
    assert prot.diagnostico()["norma_tipica"] is not None


def test_tipo_incorrecto():
    with pytest.raises(TypeError):
        Protector("no es un optimizador")
