# Baby Sense AI — Cross-Validated Evaluation & Confound Audit Report

Evaluation protocol: **5-Fold `StratifiedGroupKFold` grouped strictly by `uuid`** (zero speaker/device overlap between train and validation folds).

## 1. Top Models per Task Formulation

| Task | Feature Set | Model | Minority Aug | Macro-F1 | Balanced Acc | Macro PR-AUC | Raw Acc | Fold F1 (Mean ± Std) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `binary` | `ast` | `svm_rbf` | `True` | **0.5581** | 0.5529 | 0.8379 | 0.7899 | 0.5028 ± 0.0496 |
| `4class` | `wav2vec2` | `mlp` | `False` | **0.2727** | 0.2718 | 0.2757 | 0.7899 | 0.2713 ± 0.0598 |
| `5class` | `wav2vec2` | `logreg` | `True` | **0.2116** | 0.2133 | 0.2147 | 0.7724 | 0.2043 ± 0.0416 |

## 2. Feature Set Comparison (Best per Feature Set & Task)

| Task | Feature Set | Best Model | Macro-F1 | Balanced Acc | Macro PR-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `4class` | `ast` | `mlp` | 0.2582 | 0.2579 | 0.2648 |
| `4class` | `classical` | `lightgbm` | 0.2308 | 0.2434 | 0.2530 |
| `4class` | `wav2vec2` | `mlp` | 0.2727 | 0.2718 | 0.2757 |
| `5class` | `ast` | `logreg` | 0.1967 | 0.2017 | 0.2054 |
| `5class` | `classical` | `mlp` | 0.1849 | 0.1828 | 0.1962 |
| `5class` | `wav2vec2` | `logreg` | 0.2116 | 0.2133 | 0.2147 |
| `binary` | `ast` | `svm_rbf` | 0.5581 | 0.5529 | 0.8379 |
| `binary` | `classical` | `mlp` | 0.5500 | 0.5463 | 0.8451 |
| `binary` | `wav2vec2` | `svm_rbf` | 0.5435 | 0.5427 | 0.8400 |

## 3.1 Detailed Breakdown — `binary` (`ast` + `svm_rbf`)

### Per-Class Metrics
| Class | Precision | Recall | F1 | PR-AUC | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `other` | 0.2941 | 0.2000 | 0.2381 | 0.2196 | 75 |
| `hungry` | 0.8522 | 0.9058 | 0.8782 | 0.8379 | 382 |

### Confusion Matrix (rows=true, cols=pred)
```json
{"classes": ["other", "hungry"], "matrix": [[15, 60], [36, 346]]}
```

### Confound & Signal Audits
- **Platform audit**: iOS (n=182) Macro-F1=0.5651, BalAcc=0.5613; Android (n=275) Macro-F1=0.5496, BalAcc=0.5479
- **Silence audit**: Normal clips (n=389) Acc=0.8149 (mean conf 0.8421); High-silence >70% (n=68) Acc=0.6471 (mean conf 0.7719)
- **Confidence gating (thresh=0.55)**: Coverage=98.0% (abstained=9), Accepted Acc=0.7991, Accepted Macro-F1=0.5477

## 3.2 Detailed Breakdown — `4class` (`wav2vec2` + `mlp`)

### Per-Class Metrics
| Class | Precision | Recall | F1 | PR-AUC | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hungry` | 0.8412 | 0.9293 | 0.8831 | 0.8213 | 382 |
| `physical_distress` | 0.2000 | 0.1163 | 0.1471 | 0.1654 | 43 |
| `tired` | 0.1111 | 0.0417 | 0.0606 | 0.1013 | 24 |
| `burping` | 0.0000 | 0.0000 | 0.0000 | 0.0147 | 8 |

### Confusion Matrix (rows=true, cols=pred)
```json
{"classes": ["hungry", "physical_distress", "tired", "burping"], "matrix": [[355, 18, 8, 1], [38, 5, 0, 0], [21, 2, 1, 0], [8, 0, 0, 0]]}
```

### Confound & Signal Audits
- **Platform audit**: iOS (n=182) Macro-F1=0.3015, BalAcc=0.2944; Android (n=275) Macro-F1=0.2479, BalAcc=0.2509
- **Silence audit**: Normal clips (n=389) Acc=0.7892 (mean conf 0.8959); High-silence >70% (n=68) Acc=0.7941 (mean conf 0.8681)
- **Confidence gating (thresh=0.55)**: Coverage=96.5% (abstained=16), Accepted Acc=0.8050, Accepted Macro-F1=0.2803

## 3.3 Detailed Breakdown — `5class` (`wav2vec2` + `logreg`)

### Per-Class Metrics
| Class | Precision | Recall | F1 | PR-AUC | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hungry` | 0.8369 | 0.9136 | 0.8736 | 0.8493 | 382 |
| `discomfort` | 0.1579 | 0.1111 | 0.1304 | 0.1015 | 27 |
| `tired` | 0.0769 | 0.0417 | 0.0541 | 0.0631 | 24 |
| `belly_pain` | 0.0000 | 0.0000 | 0.0000 | 0.0477 | 16 |
| `burping` | 0.0000 | 0.0000 | 0.0000 | 0.0120 | 8 |

### Confusion Matrix (rows=true, cols=pred)
```json
{"classes": ["hungry", "discomfort", "tired", "belly_pain", "burping"], "matrix": [[349, 16, 9, 4, 4], [24, 3, 0, 0, 0], [23, 0, 1, 0, 0], [13, 0, 3, 0, 0], [8, 0, 0, 0, 0]]}
```

### Confound & Signal Audits
- **Platform audit**: iOS (n=182) Macro-F1=0.2440, BalAcc=0.2405; Android (n=275) Macro-F1=0.1892, BalAcc=0.1917
- **Silence audit**: Normal clips (n=389) Acc=0.7712 (mean conf 0.8845); High-silence >70% (n=68) Acc=0.7794 (mean conf 0.8971)
- **Confidence gating (thresh=0.55)**: Coverage=94.5% (abstained=25), Accepted Acc=0.7847, Accepted Macro-F1=0.2081