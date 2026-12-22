# Resultados ampliados: ResNet, DINOv2 y DINOv3

95 evaluaciones registradas: 65 principales y 30 de selección secundaria. Media ± desviación muestral de cinco semillas.

| Método | Accuracy (%) | F1 macro (%) |
|---|---:|---:|
| DINOv3-B + SVM lineal | 93.450 ± 0.053 | 93.426 ± 0.054 |
| DINOv3-B + softmax | 93.399 ± 0.029 | 93.402 ± 0.029 |
| DINOv3-B + k-NN | 91.071 ± 0.058 | 91.010 ± 0.060 |
| DINOv3-S + softmax | 88.918 ± 0.060 | 88.889 ± 0.063 |
| DINOv3-S + SVM lineal | 88.614 ± 0.048 | 88.508 ± 0.049 |
| DINOv2-S + softmax | 88.525 ± 0.057 | 88.502 ± 0.058 |
| DINOv2-S + SVM lineal | 88.260 ± 0.046 | 88.134 ± 0.051 |
| DINOv3-S + k-NN | 85.590 ± 0.093 | 85.340 ± 0.101 |
| ResNet ajustada | 85.309 ± 0.143 | 85.288 ± 0.148 |
| DINOv2-S + k-NN | 83.637 ± 0.084 | 83.374 ± 0.088 |
| ResNet congelada + softmax | 67.014 ± 0.031 | 66.813 ± 0.029 |
| ResNet congelada + SVM lineal | 63.489 ± 0.086 | 63.114 ± 0.088 |
| ResNet congelada + k-NN | 45.599 ± 0.075 | 43.766 ± 0.064 |

La selección secundaria usa solo validación y se informa por separado; no escoger por test. Los cinco conjuntos comparten el mismo test oficial.
