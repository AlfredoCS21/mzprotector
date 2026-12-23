"""
mzprotector.protector — El Protector Matriz Cero como complemento de cualquier optimizador de PyTorch.
Ideas: Alfredo Casanova Sancho (amortiguador Π_UV, admisión Θ = 1 − ρ/ρ_max, saneado de NaN).

    import torch
    from mzprotector import Protector

    opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)   # o AdamW, SGD, RMSprop, Adagrad...
    protector = Protector(opt)                             # una línea; el resto del código no cambia
    ...
    loss.backward()
    opt.step()                                             # el Protector actúa justo antes, solo

Antes de cada paso del optimizador:
  1. pone a cero los NaN e Inf del gradiente;
  2. amortigua el gradiente global frente a su tamaño típico:
         g ← g / sqrt(1 + |g|² / (kappa · n²)),   n² = media móvil de |g|² ya amortiguado.
Un gradiente normal casi no cambia; un pico ×100–×1000 queda en unas √kappa veces la norma típica
y no llega a los momentos ni a la memoria del optimizador. No hay umbral que ajustar.

En GPU no obliga a esperar a la CPU en ningún paso (versión 1.4).
Con precisión mixta (torch.amp.GradScaler) se deja actuar al GradScaler: si hay desbordamiento,
salta el paso él mismo, y el Protector solo ve gradientes ya desescalados.
"""
import math
import torch


def _normas_al_cuadrado(grads, disp):
    """Suma de |g|² de todos los gradientes, como tensor en `disp`, sin pasar por la CPU."""
    try:
        normas = torch._foreach_norm(grads)
    except (AttributeError, RuntimeError):
        normas = [torch.linalg.vector_norm(g) for g in grads]
    return torch.stack([n.to(disp, torch.float64) for n in normas]).square().sum()


def amortiguar(parametros, estado, kappa, beta_n):
    """Sanea y amortigua en el sitio los gradientes de `parametros` y actualiza `estado`.

    Versión 1.4: todo se calcula en el dispositivo de los gradientes (GPU), sin leer ningún número
    en cada paso, así que la GPU no tiene que esperar a la CPU. Los NaN/Inf se ponen a cero siempre,
    sin preguntar antes si los hay (saneado sin saltos, idea original de AdamMZ). Devuelve el factor
    como tensor."""
    ps = [p for p in parametros if p.grad is not None]
    if not ps:
        return None
    if any(p.grad.is_sparse for p in ps):
        raise RuntimeError("El Protector no admite gradientes dispersos.")
    grads = [p.grad for p in ps]
    disp = grads[0].device
    # ¿Había NaN/Inf? Se mira en la norma antes de sanear, sin sincronizar.
    crudo = _normas_al_cuadrado(grads, disp)
    habia_nan = ~torch.isfinite(crudo)
    for g in grads:
        torch.nan_to_num_(g, nan=0.0, posinf=0.0, neginf=0.0)
    norma2 = torch.where(habia_nan, _normas_al_cuadrado(grads, disp), crudo)
    n2 = estado["n2"]
    if n2 is None:
        n2 = norma2.clone()
    elif not torch.is_tensor(n2):
        n2 = torch.tensor(float(n2), dtype=torch.float64, device=disp)
    n2 = torch.where(n2 > 0, n2, norma2)
    f = torch.rsqrt(1.0 + norma2 / (kappa * n2 + 1e-30))
    for g in grads:
        g.mul_(f.to(g.device, g.dtype))
    estado["n2"] = beta_n * n2 + (1.0 - beta_n) * norma2 * f * f
    estado["eventos_nan"] = estado["eventos_nan"] + habia_nan.to(torch.int64)
    estado["pasos_amortiguados"] = estado["pasos_amortiguados"] + (f < 0.7).to(torch.int64)
    return f


def _numero(x):
    """Convierte un contador o un valor del estado a número de Python (solo al pedirlo)."""
    if x is None:
        return None
    return x.item() if torch.is_tensor(x) else x


def estado_nuevo():
    return {"n2": None, "eventos_nan": 0, "pasos_amortiguados": 0}


class Protector:
    """Engancha el Protector a un optimizador existente sin cambiar su clase ni su estado."""

    def __init__(self, optimizador, kappa=4.0, beta_n=0.98):
        if not isinstance(optimizador, torch.optim.Optimizer):
            raise TypeError("Protector necesita un torch.optim.Optimizer")
        if kappa <= 0 or not 0.0 < beta_n < 1.0:
            raise ValueError("kappa debe ser positivo y beta_n estar en (0, 1)")
        self.optimizador = optimizador
        self.kappa, self.beta_n = kappa, beta_n
        self.estado = estado_nuevo()
        self._gancho = optimizador.register_step_pre_hook(self._antes_del_paso)

    @torch.no_grad()
    def _antes_del_paso(self, optimizador, args, kwargs):
        params = [p for g in optimizador.param_groups for p in g["params"]]
        amortiguar(params, self.estado, self.kappa, self.beta_n)

    def quitar(self):
        """Desengancha el Protector; el optimizador vuelve a funcionar como antes."""
        self._gancho.remove()

    def diagnostico(self):
        n2 = _numero(self.estado["n2"])
        return {"eventos_nan": int(_numero(self.estado["eventos_nan"])),
                "pasos_amortiguados": int(_numero(self.estado["pasos_amortiguados"])),
                "norma_tipica": math.sqrt(n2) if n2 else None}

    def state_dict(self):
        return {"kappa": self.kappa, "beta_n": self.beta_n,
                **{k: _numero(v) for k, v in self.estado.items()}}

    def load_state_dict(self, d):
        self.kappa, self.beta_n = d["kappa"], d["beta_n"]
        self.estado = {k: d[k] for k in ("n2", "eventos_nan", "pasos_amortiguados")}


def proteger(optimizador, **kw):
    """Atajo: proteger(opt) engancha el Protector y lo devuelve."""
    return Protector(optimizador, **kw)
