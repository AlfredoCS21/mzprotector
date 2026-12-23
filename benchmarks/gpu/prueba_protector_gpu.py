
# ======================================================================================
# PRUEBA DEL PROTECTOR MATRIZ CERO 1.4 EN GPU
# Ideas del Protector (Π_UV, admisión Θ, saneado sin saltos): Alfredo Casanova Sancho
# Modelo tipo GPT-2 de caracteres (6 capas, d = 256, contexto 256) sobre Tiny Shakespeare.
# Compara AdamW solo, AdamW + recorte de PyTorch (umbral 1 y 10) y AdamW + Protector.
# Escenarios: limpio | picos (gradiente ×100–×1000 en el 1 % de los pasos y 5 NaN) | lr alta
# Duración en una T4: unos 30–40 minutos. Al final sale una tabla y una gráfica.
# ======================================================================================
import math, time, json, urllib.request, statistics as st
import torch, torch.nn as nn, torch.nn.functional as F

RAPIDO = False          # True = prueba corta para comprobar que todo funciona
DISP = "cuda" if torch.cuda.is_available() else "cpu"
print("Dispositivo:", DISP, torch.cuda.get_device_name(0) if DISP == "cuda" else "")
if DISP != "cuda":
    print("AVISO: no hay GPU. En Colab: Entorno de ejecución > Cambiar tipo de entorno > T4 GPU")

PASOS = 60 if RAPIDO else 1200
CAPAS, D, CABEZAS, CTX, LOTE = (2, 64, 4, 64, 8) if RAPIDO else (6, 256, 8, 256, 32)
SEMILLAS = [0] if RAPIDO else [0, 1]
LR, WD = 1e-3, 0.1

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


# ---------------- datos ----------------
try:
    texto = urllib.request.urlopen(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        timeout=30).read().decode("utf-8")
except Exception:
    import glob, sysconfig
    texto = "".join(open(f, encoding="utf-8", errors="ignore").read()
                    for f in sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/*.py")))[:1_100_000]
voc = sorted(set(texto)); idx = {c: i for i, c in enumerate(voc)}
datos = torch.tensor([idx[c] for c in texto], dtype=torch.long)
n = int(0.9 * len(datos)); ENT, VAL = datos[:n].to(DISP), datos[n:].to(DISP)
print(f"Texto: {len(texto):,} caracteres, vocabulario {len(voc)}")


class Bloque(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proy = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, CABEZAS, D // CABEZAS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.proy(a)
        return x + self.ff(self.n2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.pos = nn.Embedding(len(voc), D), nn.Embedding(CTX, D)
        self.bloques = nn.Sequential(*[Bloque() for _ in range(CAPAS)])
        self.nf, self.sal = nn.LayerNorm(D), nn.Linear(D, len(voc))
    def forward(self, x):
        z = self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        return self.sal(self.nf(self.bloques(z)))


def lote(fuente, g):
    i = torch.randint(len(fuente) - CTX - 1, (LOTE,), generator=g, device="cpu")
    j = i.to(fuente.device)[:, None] + torch.arange(CTX, device=fuente.device)
    return fuente[j], fuente[j + 1]


@torch.no_grad()
def evaluar(m):
    g = torch.Generator().manual_seed(7); m.eval(); tot = 0.0
    for _ in range(10):
        x, y = lote(VAL, g); tot += F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item()
    m.train(); return tot / 10


def entrenar(escenario, metodo, semilla):
    torch.manual_seed(semilla)
    m = GPT().to(DISP)
    lr = LR * (6 if escenario == "lr alta" else 1)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=WD, betas=(0.9, 0.95))
    prot = Protector(opt) if metodo == "Protector" else None
    gd = torch.Generator().manual_seed(1000 + semilla); gp = torch.Generator().manual_seed(2000 + semilla)
    picos, nans = set(), set()
    if escenario == "picos":
        inicio = PASOS // 6
        picos = set((torch.randperm(PASOS - inicio, generator=gp)[:max(1, PASOS // 100)] + inicio).tolist())
        nans = set((torch.randperm(PASOS - inicio, generator=gp)[:5] + inicio).tolist()) - picos
    factor = {s: 10 ** (2 + torch.rand(1, generator=gp).item()) for s in sorted(picos)}
    curva, saltados = [], 0
    if DISP == "cuda": torch.cuda.synchronize()
    t0 = time.time(); t_entreno = 0.0
    for paso in range(1, PASOS + 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, paso / (PASOS // 12)) * (0.5 * (1 + math.cos(math.pi * paso / PASOS)) * 0.9 + 0.1)
        x, y = lote(ENT, gd)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward()
        if paso in picos:
            with torch.no_grad():
                for p in m.parameters(): p.grad.mul_(factor[paso])
        if paso in nans:
            with torch.no_grad(): m.emb.weight.grad[0, 0] = float("nan")
        if metodo != "Protector" and (paso in picos or paso in nans):
            # los demás saltan el paso si hay NaN, como hace GradScaler (solo se comprueba donde se inyecta,
            # para no frenarlos con una lectura en cada paso)
            if not all(torch.isfinite(p.grad).all() for p in m.parameters()):
                saltados += 1; continue
        if metodo == "Recorte 1": torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if metodo == "Recorte 10": torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        opt.step()
        if paso % (PASOS // 12) == 0:
            if DISP == "cuda": torch.cuda.synchronize()
            t_entreno += time.time() - t0
            curva.append(evaluar(m))
            t0 = time.time()
    finito = all(torch.isfinite(p).all() for p in m.parameters())
    return {"escenario": escenario, "metodo": metodo, "semilla": semilla, "final": curva[-1] if finito else float("nan"),
            "curva": curva, "ms_paso": 1000 * t_entreno / PASOS, "saltados": saltados}


METODOS = ["Adam solo", "Recorte 1", "Recorte 10", "Protector"]
ESCENARIOS = ["limpio", "picos", "lr alta"]
# Calentamiento: la primera vez la GPU compila y reserva memoria; no debe contar en los tiempos
_p = PASOS; PASOS = max(24, PASOS // 20); entrenar("limpio", "Adam solo", 99); entrenar("limpio", "Protector", 99); PASOS = _p
print("Calentamiento hecho; empieza la prueba.")
R = []
total = len(METODOS) * len(ESCENARIOS) * len(SEMILLAS); k = 0; t_ini = time.time()
for e in ESCENARIOS:
    for s in SEMILLAS:
        for mt in METODOS:
            k += 1
            r = entrenar(e, mt, s); R.append(r)
            print(f"[{k:2d}/{total}] {e:8s} {mt:10s} semilla {s}: pérdida {r['final']:.3f}  "
                  f"({r['ms_paso']:.1f} ms/paso)  · {(time.time() - t_ini) / 60:.1f} min")

print("\n================ RESULTADO (pérdida de validación, menos es mejor) ================")
print(f"{'Método':12s}" + "".join(f"{e:>14s}" for e in ESCENARIOS) + f"{'ms/paso':>10s}")
for mt in METODOS:
    fila = f"{mt:12s}"
    for e in ESCENARIOS:
        v = [r["final"] for r in R if r["metodo"] == mt and r["escenario"] == e]
        fila += f"{st.mean(v):14.3f}"
    ms = [r["ms_paso"] for r in R if r["metodo"] == mt and r["escenario"] == "limpio"]
    fila += f"{st.mean(ms):10.1f}"
    print(fila)
base = st.mean([r["ms_paso"] for r in R if r["metodo"] == "Adam solo" and r["escenario"] == "limpio"])
pro = st.mean([r["ms_paso"] for r in R if r["metodo"] == "Protector" and r["escenario"] == "limpio"])
print(f"\nCoste de tiempo del Protector frente a Adam solo: {100 * (pro / base - 1):+.1f} %")
print("\nPara Claude (copia esta línea entera):")
print(json.dumps([{k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in r.items() if k2 != "curva"} for r in R]))

try:
    import matplotlib.pyplot as plt
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, e in zip(ejes, ESCENARIOS):
        for mt in METODOS:
            cs = [r["curva"] for r in R if r["metodo"] == mt and r["escenario"] == e]
            ax.plot([(i + 1) * (PASOS // 12) for i in range(len(cs[0]))], [st.mean(c) for c in zip(*cs)], label=mt)
        ax.set_title(e); ax.set_xlabel("paso"); ax.set_ylabel("pérdida de validación"); ax.set_ylim(top=4)
    ejes[0].legend(); plt.tight_layout(); plt.show()
except Exception as ex:
    print("Sin gráfica:", ex)
