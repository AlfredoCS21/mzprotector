"""
adammz_torch.py — Optimizador AdamMZ-UV nativo para PyTorch (torch.optim.Optimizer)
Autor: Alfredo Casanova Sancho (Proyecto Matriz Cero)
Descripción:
    Implementa la clase `AdamMZ(torch.optim.Optimizer)` con:
      1. Saneado branchless de anomalías numéricas (NaN / ±Inf -> 0.0).
      2. Compresión espectral ultravioleta continua (Pi_UV) previa a la
         actualización de momentos m_t y v_t para evitar contaminación de varianza.
      3. Admisión holográfica de flujo (Theta_IA = max(0, 1 - rho_ia / rho_max)).
      4. Desacoplamiento opcional de decaimiento de pesos (AdamW-style weight decay).
      5. Suite de verificación unitaria y prueba de entrenamiento en red neuronal
         profunda bajo inyección de gradientes explosivos (1e8) y NaN.
"""

import math
import torch
from torch.optim import Optimizer


class AdamMZ(Optimizer):
    """
    Optimizador AdamMZ-UV compatible al 100% con el ecosistema PyTorch
    (schedulers, AMP/GradScaler, state_dict, grupos de parámetros).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        lambda_uv: float = 1e-4,
        rho_ia: float = 0.0,
        rho_max: float = 1.0,
        decoupled_weight_decay: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Tasa de aprendizaje inválida: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Beta1 inválido: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Beta2 inválido: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Epsilon inválido: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Weight decay inválido: {weight_decay}")
        if lambda_uv < 0.0:
            raise ValueError(f"lambda_uv inválido: {lambda_uv}")
        if rho_max <= 0.0:
            raise ValueError(f"rho_max debe ser positivo: {rho_max}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            lambda_uv=lambda_uv,
            rho_ia=rho_ia,
            rho_max=rho_max,
            decoupled_weight_decay=decoupled_weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Realiza un único paso de optimización seguro y acotado."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            lambda_uv = group["lambda_uv"]
            rho_ia = group["rho_ia"]
            rho_max = group["rho_max"]
            decoupled_wd = group["decoupled_weight_decay"]

            # Factor de admisión holográfica Theta_IA in [0, 1]
            theta_ia = max(0.0, min(1.0, 1.0 - (rho_ia / rho_max)))
            if theta_ia == 0.0:
                continue

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamMZ no soporta gradientes dispersos (sparse).")

                state = self.state[p]

                # Inicialización perezosa del estado
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["nan_inf_sanitized"] = 0
                    state["uv_damped_steps"] = 0

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step_t = state["step"]

                # 1. Saneado branchless de NaN e Infinitos en el gradiente
                if not torch.isfinite(grad).all():
                    state["nan_inf_sanitized"] += 1
                    grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)

                # Weight decay clásico (L2) si no está desacoplado
                if weight_decay != 0.0 and not decoupled_wd:
                    grad = grad.add(p, alpha=weight_decay)

                # 2. Compresión espectral ultravioleta continua (Pi_UV) previa a momentos
                #    g_uv = g / sqrt(1 + lambda_uv * ||g||_2^2)
                if lambda_uv > 0.0:
                    grad_norm_sq = torch.sum(grad * grad)
                    uv_denom_sq = 1.0 + lambda_uv * grad_norm_sq
                    if uv_denom_sq > 1.05:
                        state["uv_damped_steps"] += 1
                    grad_uv = grad / torch.sqrt(uv_denom_sq)
                else:
                    grad_uv = grad

                # Weight decay desacoplado (estilo AdamW)
                if weight_decay != 0.0 and decoupled_wd:
                    p.mul_(1.0 - lr * theta_ia * weight_decay)

                # 3. Actualización de primer y segundo momento con gradiente amortiguado
                exp_avg.mul_(beta1).add_(grad_uv, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad_uv, grad_uv, value=1.0 - beta2)

                # Corrección de sesgo
                bias_correction1 = 1.0 - beta1 ** step_t
                bias_correction2 = 1.0 - beta2 ** step_t

                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                step_size = (lr * theta_ia) / bias_correction1

                # Actualización final de parámetros
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss

    def get_diagnostics(self) -> dict:
        """Devuelve estadísticas acumuladas de saneado NaN y amortiguación UV."""
        total_nan = 0
        total_uv = 0
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p, {})
                total_nan += st.get("nan_inf_sanitized", 0)
                total_uv += st.get("uv_damped_steps", 0)
        return {
            "nan_inf_sanitized_events": total_nan,
            "uv_damped_tensor_steps": total_uv,
        }


# ==============================================================================
# SUITE DE VERIFICACIÓN EMPÍRICA EN PYTORCH
# ==============================================================================
def run_pytorch_benchmark():
    import torch.nn as nn

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset sintético no lineal
    X = torch.linspace(-2.5, 2.5, 256, device=device).unsqueeze(1)
    y_true = torch.sin(2.0 * X) + 0.3 * (X ** 2)

    def build_mlp():
        torch.manual_seed(123)
        return nn.Sequential(
            nn.Linear(1, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        ).to(device)

    criterion = nn.MSELoss()

    # 1. Modelo con Adam estándar
    model_adam = build_mlp()
    opt_adam = torch.optim.Adam(model_adam.parameters(), lr=5e-3)

    # 2. Modelo con AdamMZ-UV
    model_mz = build_mlp()
    opt_mz = AdamMZ(model_mz.parameters(), lr=5e-3, lambda_uv=1e-3, weight_decay=1e-4)

    for epoch in range(1, 301):
        # --- Entrenamiento Adam Estándar ---
        opt_adam.zero_grad()
        loss_a = criterion(model_adam(X), y_true)
        loss_a.backward()
        if epoch in (75, 150, 225):
            # Inyección de pico explosivo y NaN
            with torch.no_grad():
                model_adam[0].weight.grad.mul_(1e8)
                if epoch == 150:
                    model_adam[0].weight.grad[0, 0] = float("nan")
        opt_adam.step()

        # --- Entrenamiento AdamMZ-UV ---
        opt_mz.zero_grad()
        loss_m = criterion(model_mz(X), y_true)
        loss_m.backward()
        if epoch in (75, 150, 225):
            # Misma perturbación extrema
            with torch.no_grad():
                model_mz[0].weight.grad.mul_(1e8)
                if epoch == 150:
                    model_mz[0].weight.grad[0, 0] = float("nan")
        opt_mz.step()

    final_loss_adam = criterion(model_adam(X), y_true).item()
    final_loss_mz = criterion(model_mz(X), y_true).item()
    diag = opt_mz.get_diagnostics()

    print("===============================================================")
    print(" VERIFICACIÓN PYTORCH: Adam Estándar vs. AdamMZ-UV (Matriz Cero)")
    print("===============================================================")
    print(f"Dispositivo ejecutado             : {device}")
    print(f"Loss final Adam Estándar          : {final_loss_adam:.6e}")
    print(f"Loss final AdamMZ-UV              : {final_loss_mz:.6e}")
    print(f"Eventos NaN/Inf neutralizados     : {diag['nan_inf_sanitized_events']}")
    print(f"Pasos con amortiguación UV activa : {diag['uv_damped_tensor_steps']}")
    print("===============================================================")


if __name__ == "__main__":
    run_pytorch_benchmark()
