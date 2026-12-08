# Titanic dataset

Source: [seaborn-data/titanic.csv](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv). The complete source CSV is stored in this directory. Preserve row order: passenger identifiers in the experiment count from one after the CSV header.

| Field | Role |
|---|---|
| survived | Binary target: 0 died, 1 survived |
| age | Age; missing values imputed using the training median |
| fare | Recorded fare |
| sibsp | Siblings or spouses aboard |
| parch | Parents or children aboard |
| sex | Encoded as female indicator |
| pclass | Encoded as two indicators, with first class as reference |

The dataset has 891 passengers, of whom 342 survived. Age is missing for 177 records. Other source fields are not used, including the outcome-derived `alive` column.

For each seed, the training, validation and test sets contain 534, 178 and 179 rows respectively. Preprocessing parameters are estimated exclusively from training rows. Only training outcomes are flipped; the validation and test labels and passenger features remain unchanged.

The nominal noise rates 0%, 5%, 10%, 20% and 30% correspond to 0, 27, 53, 107 and 160 changed training outcomes. The flips are nested and do not assert historical recording errors.
