# Results guide

These CSV files transcribe or summarize the reported experiment. Run `python analysis/experiment.py` to regenerate the full numerical outputs, then `python analysis/verify.py` to compare the results with the paper.

| File | Meaning |
|---|---|
| mean_results.csv | Table 2: averages across 10 splits at a two-point tolerance |
| paired_counts.csv | Table 3: exact ambiguous passenger counts before and after 30% noise |
| tolerance.csv | Table 4: mean ambiguity at four validation tolerances |
| passenger_514.csv | Split 0: selected passenger's reference prediction and votes |
| split0_transitions.csv | Split 0: disputed passenger status relative to original labels |

Percentages in these reported tables are rounded. The generated `analysis/results.csv` instead stores ambiguity, discrepancy, accuracy, noise and epsilon as proportions, not percentages. Each row identifies one of 200 combinations (10 seeds × 5 noise levels × 4 tolerances). The `kept` column counts eligible fits and `val_errors` counts reference errors on 178 validation rows.

The generated `analysis/split0_votes.csv` has 895 records: 179 fixed test passengers at five noise levels. It contains the actual outcome, reference prediction, number of survival votes and eligible pool size. A passenger is disputed when survival votes lie strictly between zero and the pool size.

At 30% noise, split 0 has 7 still-disputed, 5 newly disputed and 8 no-longer-disputed passengers. The count decreases by three, but 13 individuals change status. Votes across these fits are not estimates of survival probability.
