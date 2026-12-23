"""
mzprotector.optim — AdamMZ: AdamW con el Protector Matriz Cero ya incorporado.
Ideas: Alfredo Casanova Sancho (amortiguador Π_UV, admisión Θ = 1 − ρ/ρ_max, saneado de NaN).

Es lo mismo que `Protector(torch.optim.AdamW(...))`, en una sola clase:
    from mzprotector import AdamMZ
    opt = AdamMZ(modelo.parameters(), lr=2e-3, weight_decay=0.01)
Para usar el Protector con otro optimizador (Adam, SGD, RMSprop...), ver mzprotector.protector.
"""
import math
import warnings
import torch

from .protector import amortiguar, estado_nuevo, _numero


class AdamMZ2(torch.optim.AdamW):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                 kappa=4.0, beta_n=0.98, **kw):
        viejos = [k for k in ("lambda_uv", "rho_ia", "rho_max", "decoupled_weight_decay") if k in kw]
        for k in viejos:
            kw.pop(k)
        if viejos:
            warnings.warn("AdamMZ 1.2 ya no usa " + ", ".join(viejos) + ": el amortiguador se ajusta solo.",
                          DeprecationWarning, stacklevel=2)
        if kappa <= 0 or not 0.0 < beta_n < 1.0:
            raise ValueError("kappa debe ser positivo y beta_n estar en (0, 1)")
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, **kw)
        self.kappa, self.beta_n = kappa, beta_n
        self.mz = estado_nuevo()

    @property
    def n2(self):
        return _numero(self.mz["n2"])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        amortiguar([p for g in self.param_groups for p in g["params"]], self.mz, self.kappa, self.beta_n)
        super().step()
        return loss

    def state_dict(self):
        sd = super().state_dict()
        sd["adammz2"] = {k: _numero(v) for k, v in self.mz.items()}
        return sd

    def load_state_dict(self, state_dict):
        state_dict = dict(state_dict)
        extra = state_dict.pop("adammz2", None)
        super().load_state_dict(state_dict)
        if extra:
            self.mz = {k: extra[k] for k in ("n2", "eventos_nan", "pasos_amortiguados")}

    def diagnostico(self):
        n2 = _numero(self.mz["n2"])
        return {"eventos_nan": int(_numero(self.mz["eventos_nan"])),
                "pasos_amortiguados": int(_numero(self.mz["pasos_amortiguados"])),
                "norma_tipica": math.sqrt(n2) if n2 else None}

    # Nombre de la versión 1.x, para que el código existente siga funcionando
    def get_diagnostics(self):
        d = self.diagnostico()
        return {"nan_inf_sanitized_events": d["eventos_nan"], "uv_damped_tensor_steps": d["pasos_amortiguados"]}


AdamMZ = AdamMZ2
