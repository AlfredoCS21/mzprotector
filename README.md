# Protector Matriz Cero (mzprotector) 1.4

El Protector se engancha a cualquier optimizador de PyTorch (Adam, AdamW, SGD, RMSprop, Adagrad...) y lo hace
resistente a picos de gradiente y valores NaN, sin umbral que ajustar. No sustituye a tu optimizador: lo complementa.
Ideas: Alfredo Casanova Sancho (amortiguador ultravioleta Π_UV, admisión Θ = 1 − ρ/ρ_max). Desarrollo asistido por IA (Claude, de Anthropic).

```bash
pip install git+https://github.com/AlfredoCS21/mzprotector.git
```
(o el paquete directo: `pip install https://matrizcero.com/descargas/mzprotector-1.4.0-py3-none-any.whl`)

```python
import torch
from mzprotector import Protector

opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)   # el optimizador que ya usas
protector = Protector(opt)                             # una línea más; nada más cambia
for x, y in datos:
    opt.zero_grad()
    perdida(modelo(x), y).backward()
    opt.step()                                         # el Protector actúa justo antes, solo
print(protector.diagnostico())   # eventos NaN, pasos amortiguados, norma típica
```

- `protector.quitar()` lo desengancha; `protector.state_dict()` / `load_state_dict()` guardan su estado aparte.
- El estado del optimizador no cambia de forma: los puntos de control antiguos siguen valiendo.
- En GPU no frena: todo el cálculo se queda en la tarjeta y no obliga a esperar a la CPU en ningún paso.
- Con precisión mixta (`torch.amp.GradScaler`) funciona igual: el GradScaler salta los pasos con desbordamiento y el Protector ve gradientes ya desescalados.
- `AdamMZ` es AdamW con el Protector ya puesto, en una sola clase (`from mzprotector import AdamMZ`). Da exactamente los mismos pesos que `Protector(torch.optim.AdamW(...))`.

## Cómo funciona

Antes de cada paso del optimizador, el gradiente global g se amortigua frente a la norma típica del propio entrenamiento:

    g ← g / sqrt(1 + |g|² / (kappa · n²))

n² es la media móvil de |g|² (ya amortiguado). Un gradiente normal casi no cambia; un pico de ×100 o ×1000 se queda en unas
√kappa veces la norma típica y no contamina los momentos de Adam. Los NaN e Inf se ponen a cero. Es la idea de la admisión Θ:
medir la carga (ρ) frente a su límite (ρ_max), aquí el gradiente frente a su tamaño habitual.

Parámetros: `kappa` (4,0) y `beta_n` (0,98). Funciona con schedulers y grupos de parámetros.

## Resultados en un GPT-2 de 124 M parámetros (Kaggle, 2 × T4, 23 de diciembre de 2026)

GPT-2 pequeño (12 capas, d = 768) entrenado desde cero sobre texto real (FineWeb-Edu), 2000 pasos, AdamW, precisión
mixta fp16, 2 semillas, 12 entrenamientos. Pérdida de validación (menos es mejor).

| Optimizador | Picos de gradiente ×1000 | Tasa de aprendizaje alta (2e-3) |
| --- | --- | --- |
| AdamW sin protección | 6,574 | 6,457 |
| AdamW + `clip_grad_norm_` = 1,0 (el valor conocido para GPT-2) | **5,884** | 6,439 |
| **AdamW + Protector (kappa = 4, sin ajustar)** | 5,908 | 6,452 |

- Con picos, el Protector evita el 96 % del daño sin elegir umbral. El recorte con el umbral ya conocido queda
  0,024 mejor, de forma constante en las dos semillas.
- Con tasa alta ninguno diverge y los tres empatan: esa prueba no los distingue.
- Coste de tiempo: 0–5 %, dentro del ruido de la medida.

Conclusión: en un modelo 20 veces mayor se confirma lo del modelo pequeño. El Protector protege casi tanto como el
mejor recorte ajustado a mano, sin necesitar el umbral. Si ya conoces el umbral correcto, el recorte es un poco mejor.
Faltan entrenamientos largos y modelos de miles de millones de parámetros. Detalles en `benchmarks/gpu_grande/`.

## Resultados en GPU, modelo pequeño (NVIDIA T4, 23 de diciembre de 2026)

Modelo tipo GPT-2 de caracteres (6 capas, d = 256, contexto 256) sobre Tiny Shakespeare, 1200 pasos, AdamW, 2 semillas,
36 entrenamientos en total. Pérdida de validación (menos es mejor); tiempo por paso en el escenario normal.

| Optimizador | Normal | Picos y NaN | Tasa de aprendizaje alta | ms/paso |
| --- | --- | --- | --- | --- |
| AdamW sin protección | 1,705 | 2,241 | 1,510 | 115,2 |
| AdamW + `clip_grad_norm_` bien ajustado (1) | 1,704 | 1,706 | 1,501–1,504 | 116,4 |
| AdamW + `clip_grad_norm_` mal ajustado (10) | 1,705 | 1,815 | 1,507 | 116,0 |
| **AdamW + Protector (kappa = 4)** | **1,704** | **1,706** | **1,508–1,515** | **116,5** |

- Con picos y NaN, el Protector iguala al recorte bien ajustado sin elegir umbral, y no se salta ningún paso
  (los demás tuvieron que saltar 4–5 pasos con NaN).
- Coste de tiempo: un 1 % más que AdamW solo, lo mismo que el recorte.
- Con tasa alta las diferencias están dentro del ruido de la GPU: la misma configuración varió hasta un 1 % entre dos sesiones.
- Se probó kappa = 8 y 16: no mejoran con tasa alta (1,512 y 1,507) y protegen algo peor de los picos (1,710 y 1,717).
  Por eso kappa = 4 es el valor por defecto.

Límites: modelo de unos 5 millones de parámetros y picos inyectados. Falta probar modelos grandes y picos naturales.
Scripts y salidas en `benchmarks/gpu/`.

## Resultados en CPU

Transformer de caracteres pequeño (2 capas, d = 128), 1500 pasos, 3 semillas. Pérdida de validación (menos es mejor).
Picos: gradiente ×100–×1000 en el 1 % de los pasos, y 5 pasos con NaN.

| Optimizador | Sin picos | Con picos y NaN |
| --- | --- | --- |
| AdamW sin protección | 1,579 | 3,036 |
| AdamW + `clip_grad_norm_` con umbral bien ajustado (1) | 1,571 | 1,576 |
| AdamW + `clip_grad_norm_` con umbral mal ajustado (10) | — | 2,084 |
| **AdamW + Protector (AdamMZ)** | **1,577** | **1,582** |

Con el Protector, AdamW rinde igual que con el recorte de gradiente bien ajustado, sin tener que elegir el umbral, y no se rompe con NaN.
Si ya tienes un umbral de recorte bien ajustado, el Protector no te dará mejor pérdida. Detalle y script en `benchmarks/`.

Además, en las pruebas automáticas (`tests/`), Adam, AdamW, SGD con momento, RMSprop y Adagrad siguen aprendiendo con picos ×10⁶ y NaN
cuando llevan el Protector, y sin él acaban con los pesos en NaN.

Límites: esta comparación se hizo con AdamW, en un modelo pequeño, en CPU y con picos inyectados.

## Versiones

1.4: el cálculo se hace entero en el dispositivo (GPU), sin leer números en cada paso; los NaN se sanean siempre,
sin comprobar antes si los hay. Da los mismos resultados que la 1.3 salvo redondeo (comprobado en `tests/test_v14.py`).
Pendiente: entrenamiento repartido por trozos (FSDP, ZeRO), donde cada GPU ve solo una parte del gradiente.

1.3: el Protector funciona con cualquier optimizador (`Protector(opt)`); AdamMZ pasa a ser AdamW con el Protector.

1.2: sustituye al AdamMZ de la versión 1.1, que usaba un λ fijo y apenas protegía frente a picos grandes (pérdida 2,91 en la misma prueba).
El nombre `AdamMZ` se mantiene; los argumentos antiguos (`lambda_uv`, `rho_ia`, `rho_max`) se aceptan con un aviso y se ignoran.

Licencia MIT.

## In English

**Protector** hooks into any PyTorch optimizer (Adam, AdamW, SGD, RMSprop, Adagrad...) and makes training robust to
gradient spikes and NaN values, with no threshold to tune. One line: `Protector(opt)`. It damps each step by
g ← g / √(1 + |g|² / (κ·n²)), where n² is a running average of the damped gradient norm (κ = 4), and replaces NaN/Inf
with zeros without stopping training. On an NVIDIA T4 (character-level GPT-2-style model, 36 runs) it matched
well-tuned `clip_grad_norm_` under spikes and NaN (validation loss 1.706 vs 1.706; unprotected Adam 2.241) at about
1% extra time per step. With an already well-tuned clipping threshold it does not improve the loss; its value is that
it needs no tuning and does not break on NaN. On a 124M-parameter GPT-2 trained from scratch on FineWeb-Edu (Kaggle, 2× T4, 2000 steps, 2 seeds), with ×1000 gradient spikes Protector reached validation loss 5.908 vs 5.884 for clip_grad_norm_=1.0 (the known value for GPT-2) and 6.574 unprotected: it removes 96% of the damage without a threshold; the tuned clip stays slightly better. Long runs and billion-parameter models are still to be tested. FSDP/ZeRO are not supported yet.

Ideas: Alfredo Casanova Sancho. AI-assisted development (Claude, by Anthropic). Licence: MIT. More: https://matrizcero.com/en/protector
