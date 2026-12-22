# Food-101: ResNet-50 vs. DINOv2/DINOv3

Comparación, con cinco semillas y un protocolo auditado, de una ResNet-50 ajustada de extremo a extremo frente a clasificadores ligeros (softmax, SVM lineal, k-NN) sobre representaciones congeladas de DINOv2 y DINOv3, en clasificación de las 101 categorías de Food-101.

**Mejor resultado:** DINOv3 ViT-B/16 **congelado** + SVM lineal, con **93.45 ± 0.05 %** de accuracy en el test oficial (media ± desviación muestral de 5 semillas). No hubo ajuste fino de ningún modelo DINO.

Proyecto del curso de Machine Learning y Deep Learning Aplicados (UTEC, Lima), realizado en equipo.

![Accuracy en test por método](figures/accuracy_por_metodo.png)

## Problema y objetivo

Dada una fotografía, predecir cuál de las 101 categorías de plato de Food-101 contiene. El objetivo es clasificación de categoría; estimar porciones o valor nutricional queda fuera de alcance.

La pregunta del proyecto es cuánto rinde, y cuánto cuesta adaptar, un backbone auto-supervisado congelado frente a una CNN ajustada completa:

- ¿Un clasificador lineal sobre embeddings congelados de DINOv2/DINOv3 alcanza o supera a una ResNet-50 ajustada?
- ¿Cuánto aporta pasar de DINOv2 a DINOv3, y de tamaño Small a Base?
- ¿Cómo se ordenan las cabezas softmax, SVM lineal y k-NN?

## Enfoque

**Datos.** Food-101 (101 000 imágenes; partición oficial de 75 750 train y 25 250 test) desde `ethz/food101` en Hugging Face. Las imágenes se reducen a 224×224 (lado corto a 224, recorte central, interpolación bicúbica). Una auditoría con SHA-256 de los píxeles RGB halló 22 imágenes de train idénticas a imágenes de test, 32 duplicados internos redundantes y 4 imágenes en grupos con etiquetas contradictorias; se excluyeron esas 58 de train (75 692 elegibles). El test oficial se mantiene intacto (contiene 4 repeticiones exactas internas).

**Protocolo.** Semillas 42–46. Cada semilla define una partición estratificada distinta de 68 122 imágenes de train y 7 570 de validación, y todas usan las mismas 25 250 de test. Todos los métodos comparten cada partición, lo que permite diferencias emparejadas por semilla. Las métricas son accuracy y F1 macro (también precisión y recall macro en `results/summary/`).

**Modelos comparados.**

| Modelo | Backbone | Dimensión del embedding |
|---|---|---|
| ResNet-50 (`resnet50.tv2_in1k`, timm) | ajuste fino completo (12 épocas), y una versión congelada como control | 2048 |
| DINOv2 ViT-S/14 | congelado | 384 |
| DINOv3 ViT-S/16 | congelado | 384 |
| DINOv3 ViT-B/16 | congelado | 768 |

Los modelos DINO usan el token CLS con entrada de 224×224. Sobre los embeddings (estandarizados con estadísticos de train) se entrenan tres cabezas: **softmax** (regresión logística multinomial, L2), **SVM lineal** (pérdida de bisagra cuadrada one-vs-rest, L2) y **k-NN** (similitud coseno con pesos exponenciales). La ResNet ajustada usa AdamW (lr 3e-4, lote 32), suavizado de etiquetas 0.2, volteo horizontal, cosine con una época de calentamiento y bf16; se conserva el checkpoint de mayor accuracy de validación.

Los hiperparámetros de las cabezas DINOv3 se eligieron solo con validación (semilla 42; 6 valores de λ para softmax, 6 para SVM, 5 de k) y coincidieron con los usados para DINOv2. El detalle está en `results/dinov3_selection/` y `results/protocol.json`.

## Mi contribución

- Diseño del protocolo experimental: cinco semillas con particiones emparejadas, auditoría de duplicados y etiquetas, y congelado de hiperparámetros antes de la evaluación final.
- Ejecución de los experimentos reportados aquí, en una RTX 5070 Ti Laptop. La ejecución se repartió entre dos equipos del grupo; la repetición en la otra GPU (RTX 4070 Ti) no está integrada en este repositorio.
- Análisis y verificación de resultados: recálculo de métricas desde las predicciones guardadas (`scripts/verify_results.py`), diferencias emparejadas, matrices de confusión, UMAP y Grad-CAM.

**Aporte del equipo.** Compañeros del curso dieron retroalimentación sobre el diseño y la presentación, y participaron en el reparto de ejecuciones mencionado.

## Resultados

Test oficial de Food-101 (25 250 imágenes), media ± desviación muestral (ddof=1) de 5 semillas. Recalculado desde las predicciones guardadas con `scripts/verify_results.py`.

| Modelo | Backbone | Cabeza | Accuracy (%) | F1 macro (%) |
|---|---|---|---:|---:|
| DINOv3-B | congelada | SVM lineal | **93.45 ± 0.05** | **93.43 ± 0.05** |
| DINOv3-B | congelada | softmax | 93.40 ± 0.03 | 93.40 ± 0.03 |
| DINOv3-B | congelada | k-NN | 91.07 ± 0.06 | 91.01 ± 0.06 |
| DINOv3-S | congelada | softmax | 88.92 ± 0.06 | 88.89 ± 0.06 |
| DINOv3-S | congelada | SVM lineal | 88.61 ± 0.05 | 88.51 ± 0.05 |
| DINOv2-S | congelada | softmax | 88.53 ± 0.06 | 88.50 ± 0.06 |
| DINOv2-S | congelada | SVM lineal | 88.26 ± 0.05 | 88.13 ± 0.05 |
| DINOv3-S | congelada | k-NN | 85.59 ± 0.09 | 85.34 ± 0.10 |
| ResNet-50 | ajuste fino | softmax | 85.31 ± 0.14 | 85.29 ± 0.15 |
| DINOv2-S | congelada | k-NN | 83.64 ± 0.08 | 83.37 ± 0.09 |
| ResNet-50 | congelada | softmax | 67.01 ± 0.03 | 66.81 ± 0.03 |
| ResNet-50 | congelada | SVM lineal | 63.49 ± 0.09 | 63.11 ± 0.09 |
| ResNet-50 | congelada | k-NN | 45.60 ± 0.07 | 43.77 ± 0.06 |

Lectura descriptiva, bajo este protocolo:

- DINOv3-B + SVM supera a la ResNet-50 ajustada en +8.14 puntos de accuracy (desviación de las diferencias emparejadas 0.19; positiva en las 5 semillas).
- DINOv3-B + SVM y DINOv3-B + softmax difieren en 0.05 puntos, del orden de una desviación estándar: son prácticamente equivalentes.
- Con la misma cabeza softmax, DINOv3-S supera a DINOv2-S por +0.39 puntos; pasar de DINOv3-S a DINOv3-B añade +4.48 puntos.
- La confusión dominante es entre cortes de carne: con DINOv3-B + softmax, *steak* se predice como *filet mignon* en 13.2 % de sus imágenes de test.

Costo de la pasada hacia adelante (RTX 5070 Ti Laptop, lote 128, bf16, pesos aleatorios; no incluye E/S ni cabeza): ResNet-50 ≈ 2004 img/s (23.5 M parámetros), DINOv2-S ≈ 1641 (21.6 M), DINOv3-S ≈ 1351 (21.6 M), DINOv3-B ≈ 434 (85.6 M). Detalle en `results/summary/benchmark_v2.json`.

Más figuras: matrices de confusión por modelo ([`figures/confusiones_modelos.png`](figures/confusiones_modelos.png)), curvas de convergencia de la ResNet ([`figures/convergencia.png`](figures/convergencia.png)), UMAP ([`figures/umap_modelos.png`](figures/umap_modelos.png)) y Grad-CAM de la ResNet ajustada, con 4 aciertos y 4 errores ([`figures/gradcam.png`](figures/gradcam.png)). UMAP y Grad-CAM son cualitativos y no prueban causalidad.

### Límites

- Las cinco semillas comparten el mismo test; la desviación refleja la partición train/val (y, en la ResNet, inicialización, orden y aumentos), no cinco conjuntos de prueba independientes.
- El test oficial ya se había observado en una fase previa del proyecto (una sola semilla); DINOv3 se añadió después. Esto no es una evaluación inédita.
- Los modelos difieren en arquitectura, tamaño y corpus de preentrenamiento; las diferencias entre ellos no se atribuyen a un solo factor.
- La auditoría descarta duplicados exactos, no casi duplicados, ni posible solapamiento con los datos de preentrenamiento.
- Resultados de una sola GPU (RTX 5070 Ti Laptop). Una instalación desde cero en otro equipo no se ha validado.
- Pendientes, no realizados: ajuste fino de DINOv2/DINOv3, filtrado de etiquetas ruidosas, validación cruzada de 5 pliegues, calibración (ECE) y TTA.

## Cómo ejecutarlo

Las versiones con las que se obtuvieron los resultados están en `requirements.txt` (Python 3.13, PyTorch 2.11 con CUDA 12.8, timm 1.0.30).

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

**1. Verificar los resultados (CPU, sin imágenes).** Recalcula la tabla desde `results/test_predictions_65.csv.gz` y falla si difiere de la referencia. Este paso y las pruebas unitarias sí se ejecutaron al preparar este repositorio.

```bash
python scripts/verify_results.py
python scripts/plot_summary.py                  # regenera figures/accuracy_por_metodo.png
cd src && python -m unittest discover -s . -p "test_*.py"
```

**2. Descargar el dataset** (varios GB; elige una carpeta fuera del repositorio):

```bash
python scripts/download_data.py --output ../food101_data
```

**3. Entrenamiento y evaluación (ResNet-50 y DINOv2).** Requiere GPU CUDA con bf16 y varias horas. Son los pasos del pipeline que produjo los resultados; no se re-ejecutaron desde esta copia limpia del repositorio.

```bash
D=../food101_data
python src/audit_data.py --data-dir $D --output results/audit_v2
python src/freeze_protocol.py --data-dir $D --audit results/audit_v2 --output results/protocol_v2
python src/final_experiments.py all --data-dir $D --protocol results/protocol_v2/protocol.json \
       --features results/features_v2 --output results/runs_v2 --skip-complete
python src/summarize_runs.py --protocol results/protocol_v2/protocol.json --runs results/runs_v2 \
       --output results/summary_v2
```

**4. DINOv3.** `experiments/dinov3_s/` y `experiments/dinov3_b/` contienen el plan (`experiment_plan.json`), el código congelado que produjo los resultados (`code/`) y la procedencia de los pesos (`weights/provenance.json`: repositorio y revisión de `timm`). No se incluyen los pesos, que están bajo la [licencia DINOv3 de Meta](https://ai.meta.com/resources/models-and-libraries/dinov3-license), ni la carpeta `protocol/` con las particiones y los hashes de imagen. Una re-ejecución con identidad verificada requiere ambos.

## Estructura del repositorio

```
.
├── README.md
├── LICENSE                    MIT, solo para el código
├── requirements.txt
├── src/                       pipeline: auditoría, protocolo, extracción, cabezas, resumen, UMAP/Grad-CAM, pruebas
├── experiments/
│   ├── dinov3_s/              plan, código congelado y procedencia de pesos de DINOv3-S
│   └── dinov3_b/              ídem, DINOv3-B
├── scripts/
│   ├── verify_results.py      recalcula métricas desde las predicciones
│   ├── plot_summary.py        figura de los 13 métodos
│   └── download_data.py       descarga y prepara Food-101
├── results/
│   ├── test_predictions_65.csv.gz   predicciones de test: 13 métodos × 5 semillas
│   ├── metrics_recomputed.csv · reference_summary_pct.csv
│   ├── summary/               tablas, diferencias emparejadas, confusiones, benchmark
│   ├── dinov3_selection/      selección de hiperparámetros por validación
│   ├── resnet50_finetuned_history/  historial de entrenamiento por semilla
│   └── protocol.json · audit.json · duplicates.csv · per_class_partition_counts.csv
└── figures/
```

Los scripts de `src/` y `experiments/*/code/` conservan sin cambios los bytes con los que se ejecutaron los experimentos; por eso `common.py`, `protocol.py` y `linear_heads.py` aparecen también dentro de cada kit DINOv3.

## Créditos y referencias

Proyecto realizado en equipo para el curso de Machine Learning y Deep Learning Aplicados, UTEC. Agradezco a mis compañeros de grupo por la retroalimentación y por compartir la ejecución de experimentos.

- Bossard, L., Guillaumin, M., Van Gool, L. *Food-101 – Mining Discriminative Components with Random Forests.* ECCV 2014. Las imágenes pertenecen a sus propietarios originales; este repositorio no redistribuye el dataset (las figuras incluyen unas pocas muestras con fines ilustrativos).
- He, K., Zhang, X., Ren, S., Sun, J. *Deep Residual Learning for Image Recognition.* CVPR 2016. arXiv:1512.03385.
- Oquab, M. et al. *DINOv2: Learning Robust Visual Features without Supervision.* 2023. arXiv:2304.07193.
- Siméoni, O. et al. *DINOv3.* 2025. arXiv:2508.10104. Pesos bajo la licencia DINOv3 de Meta.
- Wightman, R. *PyTorch Image Models (timm).* https://github.com/huggingface/pytorch-image-models
- Dataset en Hugging Face: [`ethz/food101`](https://huggingface.co/datasets/ethz/food101).

## Licencia

Código bajo licencia MIT (ver `LICENSE`). El dataset, los pesos preentrenados y las imágenes de ejemplo conservan sus licencias originales.
