## Confusion matrix (rows gold, columns predicted)

| gold   |   EQ |   FWD |   BWD |   NEG |
|:-------|-----:|------:|------:|------:|
| EQ     |  140 |     4 |     4 |    26 |
| FWD    |   15 |   165 |     2 |     8 |
| BWD    |   15 |     2 |   165 |     8 |
| NEG    |   14 |    12 |    16 |    64 |

## Accuracy by gold label and length difference

|                         |   mean |   size |
|:------------------------|-------:|-------:|
| ('BWD', 'same length')  |  0.833 |     42 |
| ('BWD', 'text1 longer') |  0.667 |      6 |
| ('BWD', 'text2 longer') |  0.887 |    142 |
| ('EQ', 'same length')   |  0.714 |     56 |
| ('EQ', 'text1 longer')  |  0.847 |     59 |
| ('EQ', 'text2 longer')  |  0.847 |     59 |
| ('FWD', 'same length')  |  0.833 |     42 |
| ('FWD', 'text1 longer') |  0.887 |    142 |
| ('FWD', 'text2 longer') |  0.667 |      6 |
| ('NEG', 'same length')  |  0.698 |     53 |
| ('NEG', 'text1 longer') |  0.571 |     21 |
| ('NEG', 'text2 longer') |  0.469 |     32 |

## Bootstrap 95% CI over pair groups (1000 resamples)

- weighted F1 [0.772, 0.848]
- HardCons [0.808, 0.891]
- vs deberta-v3-base_lr3e-05_s1: F1 diff -0.001 [-0.009, 0.007], P(diff <= 0) = 0.560
- vs deberta-v3-base_lr3e-05_s1: HardCons diff +0.018 [0.004, 0.036], P(diff <= 0) = 0.010

126 errors written to errors.csv (shuffled; tag the first 100).
