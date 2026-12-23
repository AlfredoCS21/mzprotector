import copy, math, warnings
import pytest
import torch
from mzprotector import AdamMZ, AdamMZ2


def modelo_y_datos():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    X = torch.randn(256, 4)
    return m, X, X.sum(1, keepdim=True)


def entrenar(opt, m, X, y, pasos=300, picos=(), nans=()):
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
    return l.item()


def test_alias():
    assert AdamMZ is AdamMZ2


def test_aprende_igual_que_adamw_sin_picos():
    m, X, y = modelo_y_datos(); m2 = copy.deepcopy(m)
    a = entrenar(AdamMZ(m.parameters(), lr=1e-2), m, X, y)
    b = entrenar(torch.optim.AdamW(m2.parameters(), lr=1e-2), m2, X, y)
    assert a < 0.05 and abs(a - b) < 0.05


def test_picos_y_nan():
    m, X, y = modelo_y_datos(); m2 = copy.deepcopy(m)
    opt = AdamMZ(m.parameters(), lr=1e-2)
    a = entrenar(opt, m, X, y, picos=(100, 200), nans=(150,))
    assert math.isfinite(a) and a < 0.05
    d = opt.diagnostico()
    assert d["eventos_nan"] == 1 and d["pasos_amortiguados"] >= 2
    b = entrenar(torch.optim.AdamW(m2.parameters(), lr=1e-2), m2, X, y, picos=(100, 200), nans=(150,))
    assert not math.isfinite(b) or b > a   # AdamW sin protección se rompe o queda peor


def test_state_dict():
    m, X, y = modelo_y_datos()
    opt = AdamMZ(m.parameters(), lr=1e-2)
    entrenar(opt, m, X, y, pasos=50)
    o2 = AdamMZ(m.parameters(), lr=1e-2)
    o2.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert o2.n2 == opt.n2 and o2.diagnostico() == opt.diagnostico()


def test_argumentos_antiguos_avisan():
    m, _, _ = modelo_y_datos()
    with pytest.warns(DeprecationWarning):
        AdamMZ(m.parameters(), lambda_uv=1e-3, rho_ia=0.1)


def test_scheduler_y_diagnostico_antiguo():
    m, X, y = modelo_y_datos()
    opt = AdamMZ(m.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.StepLR(opt, 10)
    entrenar(opt, m, X, y, pasos=5); sch.step()
    assert set(opt.get_diagnostics()) == {"nan_inf_sanitized_events", "uv_damped_tensor_steps"}


def test_parametros_invalidos():
    m, _, _ = modelo_y_datos()
    with pytest.raises(ValueError):
        AdamMZ(m.parameters(), kappa=0)
