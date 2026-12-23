# GPT-2 de 124 M parámetros en Kaggle (2 × NVIDIA T4, 23 de diciembre de 2026)

GPT-2 pequeño (12 capas, d = 768, contexto 512, lote 8) entrenado desde cero sobre 12 M fichas de FineWeb-Edu
(muestra sample-10BT, tokenizador GPT-2), 2000 pasos, AdamW (β = 0,9/0,95, decaimiento 0,1), precisión mixta fp16
con GradScaler, calentamiento + coseno. Dos semillas por caso, 12 entrenamientos. Pérdida de validación final
(40 lotes fijos), media ± desviación entre semillas. «Peor pico» = mayor pérdida de un lote tras el paso 200.

| Situación | Variante | Pérdida val | Peor pico | ms/paso |
| --- | --- | --- | --- | --- |
| lr alto (2e-3) | AdamW solo | 6,457 ± 0,016 | 7,30 | 266 |
| lr alto (2e-3) | AdamW + clip 1,0 | 6,439 ± 0,003 | 7,19 | 256 |
| lr alto (2e-3) | AdamW + Protector | 6,452 ± 0,007 | 7,25 | 279 |
| picos ×1000 (1 % de los pasos), lr 6e-4 | AdamW solo | 6,574 ± 0,014 | 8,43 | 255 |
| picos ×1000 (1 % de los pasos), lr 6e-4 | AdamW + clip 1,0 | **5,884 ± 0,007** | 7,05 | 275 |
| picos ×1000 (1 % de los pasos), lr 6e-4 | AdamW + Protector | 5,908 ± 0,005 | 7,10 | 267 |

Lectura honesta:
- Con picos, el Protector evita el 96 % del daño (de 0,690 puntos perdidos sin protección recupera 0,666) sin elegir
  ningún umbral. El recorte 1,0 —el valor conocido para GPT-2— queda 0,024 mejor, de forma constante en las dos semillas.
- Con lr 2e-3 nadie diverge y las tres variantes empatan (diferencias de ~0,02): esta situación no los distingue.
- Tiempo por paso: diferencias de 0–5 % entre variantes, dentro del ruido (dos procesos a la vez, uno por GPU).
- Límites: 2000 pasos (pérdida aún alta, ~5,9) y picos inyectados. Faltan entrenamientos largos, picos naturales y
  modelos de miles de millones de parámetros.

Reproducir: abrir `Protector_GPT2_124M.ipynb` en Kaggle con GPU T4 x2 e Internet, y «Guardar y ejecutar todo».
El script es `prueba_grande.py` (reanudable; escribe `resultados_grande.jsonl`).
