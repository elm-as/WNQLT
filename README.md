<div align="center">

# WNQLT - Wine Quality: Duplicate Audit, Ordinal Grade Models and Colour Transfer
### 6,497 Vinho Verde Wines, 1,177 Exact Copies, Ridge vs Ordinal Logit vs LightGBM, Shuffled vs Grouped K-Fold, Red to White Transfer

<br/>

![Data](https://img.shields.io/badge/Data-UCI%20Wine%20Quality-7F1D1D?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Ridge%20%7C%20Ordinal%20Logit%20%7C%20LightGBM-0F766E?style=flat-square)
![QWK](https://img.shields.io/badge/QWK%20grouped-0.548-B45309?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**Can lab measurements predict the grade tasters give a wine? One third of the file is made of identical twins, and a shuffled cross-validation lets the model grade a wine it has already seen. This project measures how much that inflates the score, compares three ordinal approaches and checks whether a model built on red wine works on white.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>33.4%</h2><sub>wines that have an identical twin in the file</sub></td>
<td align="center"><h2>0.548</h2><sub>QWK, LightGBM, duplicates grouped</sub></td>
<td align="center"><h2>0.792 → 0.555</h2><sub>QWK on twins, shuffled vs grouped</sub></td>
<td align="center"><h2>96.5%</h2><sub>grades predicted within one point</sub></td>
<td align="center"><h2>0.18</h2><sub>QWK of LightGBM trained on white, applied to red</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Dictionary & Audit](#data-dictionary--audit)
6. [Models & Hyperparameters](#models--hyperparameters)
7. [Mathematical Formulation](#mathematical-formulation)
8. [Results](#results)
9. [Visual Evidence](#visual-evidence)
10. [Quickstart & Reproduction](#quickstart--reproduction)
11. [Project Structure](#project-structure)
12. [Scientific Conclusion](#scientific-conclusion)
13. [Roadmap](#roadmap)
14. [Author](#author)

---

## Problem & Protocol

The **UCI Wine Quality** dataset (id 186, Cortez et al., 2009) holds 11 lab measurements and a sensory grade (median of at least three tasters, 0 to 10, observed 3 to 9) for 1,599 red and 4,898 white Vinho Verde wines. It is one of the most used teaching datasets, usually with a shuffled train/test split.

- **Audit first.** 240 red and 937 white rows repeat an earlier row exactly, measurements and grade included. They may be the same wine entered twice or different bottles with identical lab results; the file does not say.
- **Two protocols on the same rows.** Shuffled 5-fold (twins can sit on both sides) vs grouped 5-fold (all copies of a wine stay in one fold). Every row is scored under both.
- **Grades are ordered.** Majority class, ridge regression rounded to the nearest grade, proportional-odds (ordinal) logit, LightGBM regression rounded. Main score: quadratic-weighted kappa (QWK), which penalizes a 5 graded 8 more than a 5 graded 6.
- **Transfer.** Train on one colour's unique wines, grade the other colour.
- **Drivers.** Ordinal logit per colour on standardized measurements.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Duplicate Groups** | Colour + 11 measurements as a key, group id and size | 6,497 rows are 5,320 distinct wines |
| **Grouped Validation** | `GroupKFold` on shuffled group ids | Removes a 0.08 QWK inflation on all wines, 0.24 on twins |
| **Model Sensitivity** | Same comparison for linear and tree models | Only the flexible model profits from twins: it memorizes them |
| **Ordinal Treatment** | Proportional-odds logit and rounded regressions, QWK | Errors weighted by distance between grades |
| **Colour Transfer** | Red ↔ white, without the colour flag | Shows the chemistry-grade link does not travel between colours |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy` |
| **Models** | `scikit-learn` (`Ridge`, `KFold`, `GroupKFold`, `cohen_kappa_score`), `statsmodels` (`OrderedModel`), `lightgbm` |
| **Visualization** | `matplotlib` (300 DPI PNG) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (12 tests: schema, duplicate grouping, twins never split, rounding, ordinal logit, kappa, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["winequality-red.csv + white.csv (6,497 rows)"] --> B["Audit: twins, conflicting grades, negatives"]
    B --> C["Group ids (5,320 distinct wines)"]
    C --> D["Shuffled 5-fold"]
    C --> E["Grouped 5-fold"]
    D --> F["Majority, Ridge, Ordinal logit, LightGBM"]
    E --> F
    C --> G["Red ↔ white transfer"]
    C --> H["Ordinal-logit drivers per colour"]
    F --> I["QWK, MAE, accuracy, figures"]
    G --> I
    H --> I

    style B fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style D fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
    style E fill:#CCFBF1,stroke:#0F766E,color:#0F172A
```

### Why Twins Leak

```mermaid
sequenceDiagram
    autonumber
    participant T as Training fold
    participant M as LightGBM
    participant V as Validation fold
    T->>M: Wine A (grade 6)
    Note over M: leaves fit wine A closely
    V->>M: Wine A' (same 11 measurements)
    M-->>V: Grade 6, recalled not predicted
    Note over T,V: grouped K-fold puts A and A' in the same fold
```

---

## Data Dictionary & Audit

| Column | Unit |
|---|---|
| `fixed_acidity`, `volatile_acidity`, `citric_acid` | g/L (tartaric, acetic, citric) |
| `residual_sugar`, `chlorides`, `sulphates` | g/L |
| `free_so2`, `total_so2` | mg/L |
| `density`, `ph`, `alcohol` | g/cm³, pH, % vol |
| `quality` | median taster grade |

Residual sugar, chlorides, sulphur dioxides and sulphates are log-transformed (`log1p`) before modelling.

| Check | Count | Action |
|---|---:|---|
| red: rows identical to an earlier row | 240 | kept, grouped for validation |
| white: rows identical to an earlier row | 937 | kept, grouped for validation |
| Duplicate groups with different grades | 0 | none found |
| Negative measurement | 0 | none found |
| Grades 3 or 9 | 35 | kept |

---

## Models & Hyperparameters

| Model | Settings |
|---|---|
| Majority class | Most frequent grade of the training fold |
| Ridge, rounded | Standardized inputs, `alpha = 1`, rounded and clipped to the training grades |
| Ordinal logit | Proportional odds, logit link, standardized inputs, BFGS |
| LightGBM, rounded | 500 trees, learning rate 0.03, 31 leaves, min 10 rows per leaf, 80% subsampling |

---

## Mathematical Formulation

Ordinal logit with cut-points $\theta_1 < \dots < \theta_{K-1}$:

$$P(y_i \le k \mid x_i) = \sigma(\theta_k - x_i^\top \beta)$$

so $\beta_j$ is the change in log-odds of a higher grade per standard deviation of measurement $j$. Quadratic-weighted kappa:

$$\kappa_w = 1 - \frac{\sum_{a,b} w_{ab} O_{ab}}{\sum_{a,b} w_{ab} E_{ab}}, \qquad w_{ab} = \frac{(a-b)^2}{(K-1)^2}$$

with $O$ the observed and $E$ the chance-expected confusion counts.

---

## Results

QWK on all 6,497 wines:

| Model | Shuffled 5-fold | Grouped 5-fold | On twins, shuffled | On twins, grouped |
|---|---:|---:|---:|---:|
| Majority class | 0.000 | 0.000 | 0.000 | 0.000 |
| Ridge, rounded | 0.425 | 0.425 | 0.417 | 0.414 |
| Ordinal logit | 0.433 | 0.423 | 0.412 | 0.396 |
| **LightGBM, rounded** | 0.628 | **0.548** | 0.792 | 0.555 |

Under the grouped protocol LightGBM grades 56.9% of wines exactly and 96.5% within one point (majority class: 43.7% and 93.2%).

| Transfer (unique wines) | Ridge | Ordinal logit | LightGBM |
|---|---:|---:|---:|
| red → white | 0.350 | 0.378 | 0.323 |
| white → red | 0.390 | 0.349 | 0.180 |

- **The leak is real and model-specific.** Ridge and ordinal logit barely move between protocols. LightGBM gains 0.08 QWK on all wines and 0.24 on wines with a twin when shuffled, because it recalls the twin's grade.
- **LightGBM still wins honestly** (0.548 vs 0.425): the grade depends on interactions and thresholds a linear score misses.
- **Extremes are hard.** Grades 3, 4, 8 and 9 are pulled towards 5-7 (see the confusion matrix); the model rarely predicts 8 and never 3 or 9.
- **Colours do not transfer.** Trained on white and applied to red, LightGBM falls to 0.18, below the linear models. Drivers differ: alcohol, volatile acidity and sulphates for red; alcohol, density and residual sugar for white. Density, alcohol and sugar are physically linked in white wine, so their separate coefficients should not be read one by one.

---

## Visual Evidence

<p align="center"><img src="images/wnqlt_protocol_gap.png" width="95%"/></p>
<p align="center"><img src="images/wnqlt_confusion_matrix.png" width="60%"/></p>
<p align="center"><img src="images/wnqlt_chemical_drivers.png" width="80%"/></p>

---

## Quickstart & Reproduction

```powershell
pip install -r requirements.txt
.\run.ps1                       # or: python main.py  (about 1 minute)
python -m pytest -q             # 12 tests
jupyter notebook notebooks/wnqlt_wine_quality_study.ipynb
```

The raw files are included in `data/raw/` (UCI, CC BY 4.0).

---

## Project Structure

```text
WNQLT/
├── main.py
├── data/raw/winequality-{red,white}.csv
├── src/
│   ├── core/                             # frozen config, contracts
│   ├── ingestion/wine_loader.py          # schema, colour merge, duplicate groups, audit
│   ├── features/wine_features.py         # log transforms, colour flag
│   ├── modeling/quality_models.py        # 4 models, shuffled and grouped splits, transfer, drivers
│   ├── evaluation/quality_evaluation.py  # QWK, MAE, accuracy, confusion
│   └── visualization/wnqlt_static_figures.py
├── notebooks/wnqlt_wine_quality_study.ipynb
├── tests/
└── images/
```

---

## Scientific Conclusion

Lab chemistry predicts taster grades only moderately: the best honest QWK is 0.548, with almost every error within one grade but extremes pulled to the middle. A third of the file consists of exact copies, and the usual shuffled split hides them on both sides of the validation: the tree model then looks 15% better on all wines and 43% better on the copied ones. Linear models are not affected, which is why the problem often goes unnoticed. Red and white wines follow different chemistry-grade relations, so one model per colour, validated with duplicates grouped, is the honest setup.

---

## Roadmap

- Cost-sensitive or ordinal-aware boosting (cumulative link objectives) to recover grades 3-4 and 8-9.
- Conformal prediction sets over grades.
- Taster-level data, if it existed, to separate wine quality from taster noise.

---

## Author

**elm-as** · ElmasCore, "From Data to Systems" · part of the [DataScience hub](https://github.com/elm-as/DataScience)

Data: Cortez, P., Cerdeira, A., Almeida, F., Matos, T. & Reis, J. (2009). *Modeling wine preferences by data mining from physicochemical properties*. Decision Support Systems 47(4). UCI Machine Learning Repository, Wine Quality (id 186), CC BY 4.0.
