## Confusion matrix (rows gold, columns predicted)

| gold   |   EQ |   FWD |   BWD |   NEG |
|:-------|-----:|------:|------:|------:|
| EQ     |  141 |     3 |     4 |    26 |
| FWD    |   13 |   164 |     2 |    11 |
| BWD    |   13 |     2 |   165 |    10 |
| NEG    |   14 |    12 |    16 |    64 |

## Accuracy by gold label and length difference

|                         |   mean |   size |
|:------------------------|-------:|-------:|
| ('BWD', 'same length')  |  0.833 |     42 |
| ('BWD', 'text1 longer') |  0.667 |      6 |
| ('BWD', 'text2 longer') |  0.887 |    142 |
| ('EQ', 'same length')   |  0.714 |     56 |
| ('EQ', 'text1 longer')  |  0.864 |     59 |
| ('EQ', 'text2 longer')  |  0.847 |     59 |
| ('FWD', 'same length')  |  0.833 |     42 |
| ('FWD', 'text1 longer') |  0.88  |    142 |
| ('FWD', 'text2 longer') |  0.667 |      6 |
| ('NEG', 'same length')  |  0.698 |     53 |
| ('NEG', 'text1 longer') |  0.571 |     21 |
| ('NEG', 'text2 longer') |  0.469 |     32 |

## Bootstrap 95% CI over pair groups (1000 resamples)

- weighted F1 [0.774, 0.846]
- HardCons [0.788, 0.873]
- vs baseline_features_lr: F1 diff +0.290 [0.231, 0.349], P(diff <= 0) = 0.000
- vs baseline_features_lr: HardCons diff +0.152 [0.085, 0.220], P(diff <= 0) = 0.000

126 errors written to errors.csv (shuffled; tag the first 100).
