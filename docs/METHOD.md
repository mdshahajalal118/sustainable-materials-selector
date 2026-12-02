# Method

## 1. Inputs

Each mix is described by the mass of seven ingredients per cubic metre of concrete (cement, blast-furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate) and the age at testing in days.

## 2. Strength prediction

Three models are fitted with scikit-learn's `HistGradientBoostingRegressor` using quantile (pinball) loss at the 10th, 50th and 90th percentiles. Settings: 400 iterations, learning rate 0.06, at most 15 leaves per tree, at least 10 samples per leaf. The settings were chosen by hand and have not been tuned.

Because the three models are fitted separately their predictions can cross; they are sorted so that q10 ≤ q50 ≤ q90.

## 3. Calibrating the band

On mixes held out of training, the raw 10–90% band contained only 54% of real results instead of 80%. The band is corrected by conformalized quantile regression:

1. Split the mixes into five groups, keeping all ages of the same mix composition in the same group.
2. For each group, fit the three models on the other four groups and predict the held-out group.
3. For each held-out result compute the score `max(q10 − y, y − q90)`: how far the result lies outside the band (negative if inside).
4. Take the 80th percentile of the scores (with the finite-sample correction `(1 + 1/n)`). This is the widening, 2.5 MPa on the full data set.
5. Fit the final models on all data and report `q10 − widening` and `q90 + widening`.

## 4. Why the validation is grouped

The data set contains 1,030 results from 427 distinct mix compositions; most mixes were tested at several ages. If individual results are split at random, a model can be tested on a mix it has already seen at a different age, which flatters it (R² 0.92). All validation here keeps the ages of a mix together (R² 0.89).

## 5. Reliability

Let `q10`, `q50`, `q90` be the calibrated predictions and `f` the required strength. Assuming a normal distribution,

```
sigma       = (q90 − q10) / 2.563
reliability = Φ((q50 − f) / sigma)
```

where 2.563 is the distance between the 10th and 90th percentiles of a standard normal distribution and Φ is its cumulative distribution function. This is the model's estimate of the chance that a laboratory specimen of this mix reaches `f`. It is not the reliability index of a structural design code and it does not include field variability.

## 6. Embodied carbon and cost

```
carbon per m³ = Σ (mass of ingredient × carbon factor)
cost per m³   = Σ (mass of ingredient × unit price)
```

Factors and prices are read from `config/factors.yaml`.

## 7. Eligibility and ranking

A mix is ranked only if its reliability is at least the chosen minimum (default 0.90) and every input lies within the range of the training data. Eligible mixes are ranked with TOPSIS:

1. Divide each criterion by its Euclidean norm across the eligible mixes and multiply by its weight.
2. Find the ideal point (best value of each criterion) and the anti-ideal point (worst value).
3. Score = distance to anti-ideal ÷ (distance to ideal + distance to anti-ideal), between 0 and 1.

The score depends on which mixes are being compared; adding or removing a mix can change the scores of the others.
