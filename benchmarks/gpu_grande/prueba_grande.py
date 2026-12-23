"""Prueba grande del Protector Matriz Cero: GPT-2 de 124 M parámetros sobre FineWeb-Edu.
Compara AdamW sin protección, AdamW + recorte estándar (clip 1.0) y AdamW + Protector,
con ritmo de aprendizaje alto y con picos de gradiente inyectados. Reanudable."""
import argparse, json, math, os, time, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--parte", type=int, default=0)
p.add_argument("--de", type=int, default=1)
p.add_argument("--datos", default="/kaggle/working/datos")
p.add_argument("--salida", default="/kaggle/working/resultados_grande.jsonl")
p.add_argument("--pasos", type=int, default=2000)
p.add_argument("--mini", action="store_true", help="modelo diminuto para comprobar el código")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
AMP = dev == "cuda"
if a.mini:
    CFG = dict(capas=2, cabezas=2, dim=64, bloque=64, lote=4)
else:
    CFG = dict(capas=12, cabezas=12, dim=768, bloque=512, lote=8)
VOCAB = 50304

class Bloque(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.ln1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.proy = nn.Linear(d, d)
        s.ln2 = nn.LayerNorm(d); s.fc = nn.Linear(d, 4 * d); s.fc2 = nn.Linear(4 * d, d)
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, 2)
        q, k, v = (t.view(B, T, s.h, C // s.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.proy(y.transpose(1, 2).reshape(B, T, C))
        return x + s.fc2(F.gelu(s.fc(s.ln2(x)), approximate="tanh"))

class GPT(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.tok = nn.Embedding(VOCAB, c["dim"]); s.pos = nn.Embedding(c["bloque"], c["dim"])
        s.bloques = nn.ModuleList(Bloque(c["dim"], c["cabezas"]) for _ in range(c["capas"]))
        s.lnf = nn.LayerNorm(c["dim"]); s.cab = nn.Linear(c["dim"], VOCAB, bias=False)
        s.cab.weight = s.tok.weight
        for n, m in s.named_modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                std = 0.02 / math.sqrt(2 * c["capas"]) if n.endswith(("proy", "fc2")) else 0.02
                nn.init.normal_(m.weight, 0, std)
                if isinstance(m, nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(s, idx, y=None):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in s.bloques: x = b(x)
        z = s.cab(s.lnf(x))
        return F.cross_entropy(z.float().view(-1, VOCAB), y.view(-1))

def lotes(arr, n, gen):
    i = torch.randint(len(arr) - CFG["bloque"] - 1, (n,), generator=gen).numpy()
    x = np.stack([arr[j:j + CFG["bloque"]] for j in i]).astype(np.int64)
    y = np.stack([arr[j + 1:j + 1 + CFG["bloque"]] for j in i]).astype(np.int64)
    return torch.from_numpy(x).to(dev, non_blocking=True), torch.from_numpy(y).to(dev, non_blocking=True)

def cargar(nombre):
    f = os.path.join(a.datos, nombre)
    if a.mini and not os.path.exists(f):
        return np.random.RandomState(0).randint(0, 1000, 200_000).astype(np.uint16)
    return np.memmap(f, dtype=np.uint16, mode="r")

tren, val = cargar("tren.bin"), cargar("val.bin")

@torch.no_grad()
def evaluar(m, n=40):
    m.eval(); g = torch.Generator().manual_seed(1234); t = 0.0
    for _ in range(n):
        x, y = lotes(val, CFG["lote"], g)
        with torch.autocast(dev, dtype=torch.float16, enabled=AMP): t += m(x, y).item()
    m.train(); return t / n

def correr(var, cond, semilla):
    torch.manual_seed(semilla); random.seed(semilla)
    m = GPT(CFG).to(dev)
    lr_max = 2e-3 if cond == "lr_alto" else 6e-4
    decae = [q for n, q in m.named_parameters() if q.dim() >= 2]
    no = [q for n, q in m.named_parameters() if q.dim() < 2]
    opt = torch.optim.AdamW([{"params": decae, "weight_decay": 0.1}, {"params": no, "weight_decay": 0.0}],
                            lr=lr_max, betas=(0.9, 0.95), eps=1e-8, fused=(dev == "cuda"))
    prot = None
    if var == "protector":
        from mzprotector import Protector
        prot = Protector(opt)
    escala = torch.amp.GradScaler(dev, enabled=AMP)
    gen = torch.Generator().manual_seed(semilla)
    rng = random.Random(semilla + 99)
    picos = set(rng.sample(range(200, a.pasos), max(1, a.pasos // 100))) if cond == "picos" else set()
    calent = max(1, a.pasos // 20)
    hist, peor, t0, sincro = [], 0.0, None, 0
    for paso in range(a.pasos):
        if paso == 20:
            if dev == "cuda": torch.cuda.synchronize()
            t0 = time.time()
        lr = lr_max * (paso + 1) / calent if paso < calent else \
             0.1 * lr_max + 0.45 * lr_max * (1 + math.cos(math.pi * (paso - calent) / (a.pasos - calent)))
        for g_ in opt.param_groups: g_["lr"] = lr
        x, y = lotes(tren, CFG["lote"], gen)
        with torch.autocast(dev, dtype=torch.float16, enabled=AMP):
            perd = m(x, y)
        escala.scale(perd).backward()
        escala.unscale_(opt)
        if paso in picos:
            for q in m.parameters():
                if q.grad is not None: q.grad.mul_(1000.0)
        if var == "clip1":
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        escala.step(opt); escala.update(); opt.zero_grad(set_to_none=True)
        if paso % 50 == 0:
            v = perd.item()
            if not math.isfinite(v): v = 99.0
            peor = max(peor, v) if paso >= 200 else peor
            hist.append((paso, round(v, 4)))
            if paso % 250 == 0:
                print(f"[{var}/{cond}/s{semilla}] paso {paso} pérdida {v:.3f}", flush=True)
    if dev == "cuda": torch.cuda.synchronize()
    ms = 1000 * (time.time() - t0) / max(1, a.pasos - 20)
    fin = evaluar(m)
    r = dict(variante=var, condicion=cond, semilla=semilla, val_final=round(fin, 4) if math.isfinite(fin) else None,
             peor_perdida_tras_200=round(peor, 3), ms_por_paso=round(ms, 1), pasos=a.pasos,
             gpu=torch.cuda.get_device_name() if dev == "cuda" else "cpu", historia=hist)
    if prot is not None: r["diagnostico"] = {k: (float(v) if hasattr(v, "__float__") else v) for k, v in prot.diagnostico().items()}
    return r

hechos = set()
if os.path.exists(a.salida):
    for l in open(a.salida):
        try: d = json.loads(l); hechos.add((d["variante"], d["condicion"], d["semilla"]))
        except Exception: pass
trabajos = [(v, c, s) for s in (1, 2) for c in ("lr_alto", "picos") for v in ("adamw", "clip1", "protector")]
mios = [t for i, t in enumerate(trabajos) if i % a.de == a.parte and t not in hechos]
print(f"parte {a.parte}: {len(mios)} entrenamientos pendientes, dispositivo {dev}", flush=True)
for t in mios:
    r = correr(*t)
    with open(a.salida, "a") as f: f.write(json.dumps(r) + "\n")
    print("HECHO", t, r["val_final"], f'{r["ms_por_paso"]} ms/paso', flush=True)
