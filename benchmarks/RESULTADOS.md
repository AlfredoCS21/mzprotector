# Protector Matriz Cero — prueba de AdamMZ (22 de diciembre de 2026)

Ideas de AdamMZ (Π_UV, admisión Θ, saneado de NaN): Alfredo Casanova Sancho.

**Montaje.** Transformer de caracteres (2 capas, d = 128, contexto 64) entrenado 1500 pasos sobre código
de la biblioteca de Python, en CPU. Pérdida de validación (entropía cruzada, menos es mejor). 3 semillas por caso.
Picos: gradiente ×100–×1000 en 15 pasos (1 %). Picos+NaN: además 5 pasos con NaN.
Todos usan AdamW (lr 2e-3, wd 0,01); los que no sanean NaN saltan ese paso, como hace GradScaler.
Reproducir (con mzprotector instalado): `python3 banco_optimizadores.py ESCENARIO OPTIMIZADOR SEMILLA`; los resultados de 22/12/2026 (Python 3.13, PyTorch 2.16) están en resultados.jsonl. El texto de entrenamiento es la biblioteca estándar de Python, así que otra versión de Python da cifras algo distintas.

| Optimizador | Limpio | Con picos | Picos + NaN |
| --- | --- | --- | --- |
| Adam sin protección | 1,579 | 3,138 | 3,036 |
| Adam + recorte de PyTorch (umbral 1, bien ajustado) | 1,571 | 1,574 | 1,576 |
| Adam + recorte con umbral 10 (mal ajustado) | — | — | 2,084 |
| SPAM (reimplementado del artículo, ICLR 2025) | 1,604 | 3,039 | 2,763 |
| AdamMZ 1.1, retirada (λ fijo, por tensor) | 1,581 | 2,855 | 2,910 |
| **AdamMZ 1.2 (Π_UV relativa a la norma típica)** | **1,577** | — | **1,582** |

**Lectura.**
- AdamMZ 1.1 mejora poco a Adam sin protección: con λ fijo, un pico ×1000 sigue entrando en los momentos.
- AdamMZ 1.2 ignora los picos y los NaN y queda igual que el recorte de PyTorch bien ajustado, sin umbral que ajustar.
  El recorte con un umbral mal elegido pierde mucho (2,08). Ese es el argumento del Protector: recorte sin ajuste + NaN seguros.
- SPAM rinde mal aquí; puede deberse a nuestra reimplementación o a que sus parámetros están pensados para modelos grandes.

**Límites.** Modelo pequeño, CPU, picos inyectados (no naturales), 3 semillas. Falta repetir con un modelo
mayor en GPU y con picos reales (por ejemplo, lr alta o datos ruidosos).
