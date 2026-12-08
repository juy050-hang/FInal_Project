# When Do Models Disagree About a Titanic Passenger?

**Junhang Yu | UC San Diego, Halıcıoğlu Data Science Institute | Course final project**

This study investigates how controlled training-label noise changes predictive multiplicity among logistic regression models with similar validation performance. Equal accuracy does not imply agreement on individual predictions.

## Main findings

At a two-percentage-point validation tolerance, mean ambiguity increases from 14.97% with original labels to 17.54% with 30% noise. Five of ten splits show increases and five show decreases.

| Labels flipped | Ambiguity (%) | Discrepancy (%) | Reference test accuracy (%) | Mean eligible fits |
|---:|---:|---:|---:|---:|
| 0% | 14.97 | 8.16 | 79.22 | 29.5 |
| 5% | 17.26 | 10.06 | 78.99 | 31.6 |
| 10% | 18.83 | 11.28 | 79.11 | 32.6 |
| 20% | 18.55 | 10.61 | 79.55 | 21.4 |
| 30% | 17.54 | 11.06 | 78.10 | 14.4 |

![Noise and predictive disagreement](figures/noise.svg)

## Sensitivity to model selection

Mean ambiguity (%) at each validation error tolerance:

| Tolerance (percentage points) | 0% | 5% | 10% | 20% | 30% |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.27 | 9.61 | 8.66 | 9.33 | 7.37 |
| 2 | 14.97 | 17.26 | 18.83 | 18.55 | 17.54 |
| 3 | 21.28 | 20.89 | 24.02 | 24.75 | 23.63 |
| 5 | 24.36 | 25.08 | 27.15 | 29.78 | 31.73 |

![Sensitivity to validation tolerance](figures/tolerance.svg)

At a strict one-point tolerance, 30% noise reduces mean ambiguity; at five points, it increases ambiguity.

## Paired comparisons and passenger 514

![Paired split changes](figures/paired.svg)

In split 0, all 20 eligible fits predict survival for passenger 514 with clean labels. At 30% noise, two of three predict survival, but the reference predicts death. These votes are not a survival probability.

Comparing clean labels and 30% noise, 7 passengers remain disputed, 5 become newly disputed, and 8 become unanimous. Thus 13 passengers change disagreement status despite a net decrease of three.

![Disagreement transitions](figures/turnover.svg)

## Experimental design

- 891 Titanic records; 534 training, 178 validation and 179 test passengers per stratified split (seeds 0–9).
- Features: age, fare, siblings/spouses, parents/children, sex and two ticket-class indicators. Training-only median imputation and standardization. The outcome-derived alive column is excluded.
- Nested training-label flips: 0%, 5%, 10%, 20%, 30%. Validation and test data stay fixed within each split.
- 80 logistic regression fits per condition: full training data plus 19 bootstraps, each with C = 0.01, 0.1, 1, 10. Bootstrap draws are reused across noise conditions.
- Select the first fit with minimum validation error as reference; retain fits within 1, 2, 3 or 5 percentage points. No test labels enter model selection.
- **Ambiguity:** proportion of test passengers for whom any eligible fit disagrees with the reference.
- **Discrepancy:** largest proportion changed by any single eligible fit.

## Reproduce

Use Python 3.13 and install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
python analysis/check_data.py
python -m unittest discover -s analysis -p 'test_*.py'
python analysis/experiment.py
python analysis/verify.py
```

The experiment regenerates split-level results, passenger vote counts, transition counts and four PNG/PDF plots. The verification script checks the paper's reported tables and passenger case study. The dataset is the original [seaborn-data Titanic CSV](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv). The reported values were previously reproduced using an equivalent seven-column projection of Titanic training data.

The first two checks validate the dataset and metric definitions without training all 4,000 models. Full reproduction then checks the paper's results, the monotonicity of ambiguity as the tolerance grows within each condition, and fixed passenger identities across noise levels.

See the [data dictionary](analysis/DATA.md) and [results guide](results/README.md) for the data and output conventions.

## Repository layout

- `analysis/titanic.csv`: original Titanic data.
- `analysis/experiment.py`: reconstructed Appendix A code.
- `analysis/verify.py`: checks against reported results and experiment invariants.
- `analysis/metrics.py`: eligibility and predictive multiplicity measures.
- `analysis/check_data.py` and `analysis/test_metrics.py`: lightweight data and metric tests.
- `results/`: reported numerical tables and passenger case.
- `figures/`: SVG previews based on reported results; regenerated PNG/PDF plots.
- `PROJECT_BOARD.md`: project tasks and completion evidence.
- `requirements.txt`: Python dependencies.

## Limitations

A finite pool may miss other competitive models. Random flips simulate only one type of recording error. The ten splits reuse the same 891 records, so the results measure partition sensitivity rather than generalization. Noise changes both the fitted models and the number of eligible fits.

## References

- Marx, C., Calmon, F., & Ustun, B. (2020). [Predictive Multiplicity in Classification](https://proceedings.mlr.press/v119/marx20a.html). ICML, PMLR 119, 6765–6774.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830.
- [Seaborn-data: Titanic passenger records](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv).

ChatGPT assisted with code implementation and reading the research paper, as disclosed in the paper. Repository packaging reconstructs Appendix A and adds verification checks.
