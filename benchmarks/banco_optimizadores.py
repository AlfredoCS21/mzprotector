#!/usr/bin/env python3
"""
banco_optimizadores.py — Prueba del Protector Matriz Cero (AdamMZ-UV) frente a las alternativas.
Ideas de AdamMZ (Π_UV, Θ_IA, saneado de NaN): Alfredo Casanova Sancho. Banco: diciembre de 2026.

Modelo: transformer de caracteres (2 capas, d = 128, contexto 64) sobre código de la biblioteca de Python.
Escenarios:  limpio | picos (gradiente ×100–×1000 en el 1 % de los pasos) | picos+NaN (además, 5 pasos con NaN)
Optimizadores (todos AdamW, lr 2e-3, wd 0,01, mismo modelo y datos):
  adam       AdamW + salto del paso si hay NaN/Inf (lo que hace GradScaler)
  clip       AdamW + clip_grad_norm_(1,0) + salto si hay NaN/Inf (la práctica habitual)
  spam       SPAM (Huang et al., ICLR 2025): recorte por parámetro si g² > θ·v (θ = 5000), reinicio
             de momentos cada 500 pasos con calentamiento coseno de 150 pasos; + salto si hay NaN/Inf
  adammz     AdamMZ 1.1, retirada (adammz_torch.py, lambda_uv = 1e-3), solo para comparar
  adammz2    AdamMZ 1.2 (mzprotector): Π_UV relativa a la norma típica, sin umbral fijo
  clip10     como clip, pero con el umbral mal elegido (10 en vez de 1)
Uso: python3 banco_optimizadores.py ESCENARIO OPTIMIZADOR SEMILLA  -> imprime una línea JSON
"""
import json, math, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from adammz_torch import AdamMZ   # versión 1.1, retirada; solo para comparar
from mzprotector import AdamMZ2  # versión 1.2 (pip install mzprotector)

torch.set_num_threads(1)
PASOS, LOTE, CTX, LR, WD = 1500, 32, 64, 2e-3, 0.01


class SPAM(torch.optim.Optimizer):
    """SPAM denso (densidad 1) según el pseudocódigo del artículo."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 theta=5000.0, intervalo=500, calentamiento=150):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.theta, self.intervalo, self.calent, self.t = theta, intervalo, calentamiento, 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        fase = self.t % self.intervalo
        reinicio = fase == 0
        escala = 1.0 if self.t < self.intervalo else 0.5 * (1 - math.cos(math.pi * min(fase, self.calent) / self.calent))
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st or reinicio:
                    st["m"] = torch.zeros_like(p); st["v"] = torch.zeros_like(p); st["k"] = 0
                m, v, gr = st["m"], st["v"], p.grad.clone()
                if st["k"] > 0:                          # recorte consciente de picos
                    lim = self.theta * v
                    pico = gr * gr > lim
                    gr[pico] = gr[pico].sign() * lim[pico].sqrt()
                st["k"] += 1
                m.mul_(b1).add_(gr, alpha=1 - b1)
                v.mul_(b2).addcmul_(gr, gr, value=1 - b2)
                mh = m / (1 - b1 ** st["k"]); vh = v / (1 - b2 ** st["k"])
                p.mul_(1 - g["lr"] * escala * g["weight_decay"])
                p.addcdiv_(mh, vh.sqrt().add_(g["eps"]), value=-g["lr"] * escala)


class Bloque(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x, mascara):
        a = self.n1(x)
        x = x + self.att(a, a, a, attn_mask=mascara, need_weights=False)[0]
        return x + self.ff(self.n2(x))


class Modelo(nn.Module):
    def __init__(self, V, d=128, capas=2, h=4):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Parameter(torch.zeros(CTX, d))
        self.bloques = nn.ModuleList(Bloque(d, h) for _ in range(capas))
        self.nf, self.sal = nn.LayerNorm(d), nn.Linear(d, V)
        self.register_buffer("mascara", torch.triu(torch.full((CTX, CTX), float("-inf")), 1))
    def forward(self, x):
        z = self.emb(x) + self.pos[: x.shape[1]]
        for b in self.bloques:
            z = b(z, self.mascara)
        return self.sal(self.nf(z))


def corpus():
    """Código de la biblioteca estándar de Python (3 millones de caracteres), igual en cualquier equipo con Python."""
    import glob, sysconfig
    fs = sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/*.py"))
    return "".join(open(f, encoding="utf-8", errors="ignore").read() for f in fs)[:3_000_000]


def main(escenario, nombre, semilla):
    texto = corpus()
    voc = sorted(set(texto)); idx = {c: i for i, c in enumerate(voc)}
    datos = torch.tensor([idx[c] for c in texto], dtype=torch.long)
    n = int(0.9 * len(datos)); entreno, valid = datos[:n], datos[n:]

    torch.manual_seed(semilla)
    modelo = Modelo(len(voc))
    if nombre == "adammz":
        opt = AdamMZ(modelo.parameters(), lr=LR, weight_decay=WD, lambda_uv=1e-3)
    elif nombre == "adammz2":
        opt = AdamMZ2(modelo.parameters(), lr=LR, weight_decay=WD)
    elif nombre == "spam":
        opt = SPAM(modelo.parameters(), lr=LR, weight_decay=WD)
    else:
        opt = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=WD)

    gen_datos = torch.Generator().manual_seed(1000 + semilla)     # mismos lotes para todos
    gen_picos = torch.Generator().manual_seed(2000 + semilla)     # mismos picos para todos
    picos, nans = set(), set()
    if escenario in ("picos", "picos+nan"):
        picos = set(torch.randperm(PASOS - 200, generator=gen_picos)[:15].add(200).tolist())
    factores = {s: 10 ** (2 + torch.rand(1, generator=gen_picos).item()) for s in sorted(picos)}
    if escenario == "picos+nan":
        nans = set(torch.randperm(PASOS - 200, generator=gen_picos)[:5].add(200).tolist()) - picos

    def lote(fuente, g):
        i = torch.randint(len(fuente) - CTX - 1, (LOTE,), generator=g)
        return torch.stack([fuente[j:j + CTX] for j in i]), torch.stack([fuente[j + 1:j + CTX + 1] for j in i])

    def evaluar():
        g = torch.Generator().manual_seed(7)
        modelo.eval(); tot = 0.0
        with torch.no_grad():
            for _ in range(20):
                x, y = lote(valid, g)
                tot += F.cross_entropy(modelo(x).flatten(0, 1), y.flatten()).item()
        modelo.train(); return tot / 20

    curva, saltados, t0 = [], 0, time.time()
    for paso in range(1, PASOS + 1):
        for gr in opt.param_groups:                       # calentamiento lineal de 100 pasos
            gr["lr"] = LR * min(1.0, paso / 100)
        x, y = lote(entreno, gen_datos)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(modelo(x).flatten(0, 1), y.flatten()).backward()
        with torch.no_grad():
            if paso in picos:
                for p in modelo.parameters():
                    p.grad.mul_(factores[paso])
            if paso in nans:
                modelo.emb.weight.grad[0, 0] = float("nan")
        if nombre not in ("adammz", "adammz2"):
            finito = all(torch.isfinite(p.grad).all() for p in modelo.parameters())
            if not finito:
                saltados += 1
                continue
            if nombre == "clip":
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            if nombre == "clip10":
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 10.0)
        opt.step()
        if paso % 100 == 0:
            curva.append(round(evaluar(), 4))
    vivos = all(torch.isfinite(p).all() for p in modelo.parameters())
    print(json.dumps({"escenario": escenario, "opt": nombre, "semilla": semilla, "final": curva[-1],
                      "media_curva": round(sum(curva) / len(curva), 4), "curva": curva,
                      "pesos_finitos": bool(vivos), "pasos_saltados": saltados,
                      "segundos": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
