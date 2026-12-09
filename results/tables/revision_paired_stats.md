# Paired statistics (plan 11)

Δ = pairwise F1(A) − F1(B) on the same seed (synthetic) or scene (AI City). With n = 5 the smallest possible two-sided Wilcoxon p is 0.0625, so the test cannot reach 0.05 at 5 seeds: use the t interval, or move to 10 seeds (plan 11.1).

## E1 normal

| Comparison (A − B) | n | Mean Δ F1 | 95% CI (t) | CI excludes 0 | Wilcoxon p | A better |
|---|---|---|---|---|---|---|
| ours − B1_offline | 5 | -0.0028 | ± 0.0014 | **yes** | 0.062 | 0/5 |
| ours − B3_no_correction | 5 | +0.0122 | ± 0.0045 | **yes** | 0.062 | 5/5 |
| ours − B4_no_constraints | 5 | +0.0450 | ± 0.0399 | **yes** | 0.125 | 4/5 |
| ours_two_level − ours | 5 | -0.0077 | ± 0.0084 | no | 0.125 | 1/5 |
| ours_two_level − ours_two_level_a | 5 | +0.0118 | ± 0.0052 | **yes** | 0.062 | 5/5 |

## E1 hard

| Comparison (A − B) | n | Mean Δ F1 | 95% CI (t) | CI excludes 0 | Wilcoxon p | A better |
|---|---|---|---|---|---|---|
| ours − B1_offline | 5 | -0.0096 | ± 0.0021 | **yes** | 0.062 | 0/5 |
| ours − B3_no_correction | 5 | +0.0222 | ± 0.0095 | **yes** | 0.062 | 5/5 |
| ours − B4_no_constraints | 5 | +0.1131 | ± 0.0336 | **yes** | 0.062 | 5/5 |
| ours_two_level − ours | 5 | -0.0640 | ± 0.0210 | **yes** | 0.062 | 0/5 |
| ours_two_level − ours_two_level_a | 5 | +0.0176 | ± 0.0035 | **yes** | 0.062 | 5/5 |

## E9 normal: two-level (b) at each radius − centralized

| Comparison (A − B) | n | Mean Δ F1 | 95% CI (t) | CI excludes 0 | Wilcoxon p | A better |
|---|---|---|---|---|---|---|
| radius 0 s | 5 | -0.0077 | ± 0.0084 | no | 0.125 | 1/5 |
| radius 10 s | 5 | -0.0059 | ± 0.0086 | no | 0.188 | 1/5 |
| radius 20 s | 5 | -0.0051 | ± 0.0063 | no | 0.125 | 1/5 |
| radius 30 s | 5 | -0.0034 | ± 0.0047 | no | 0.062 | 0/5 |
| radius 45 s | 5 | -0.0001 | ± 0.0022 | no | 1.000 | 3/5 |
| radius all cameras | 5 | +0.0007 | ± 0.0012 | no | 0.188 | 4/5 |

## E9 hard: two-level (b) at each radius − centralized

| Comparison (A − B) | n | Mean Δ F1 | 95% CI (t) | CI excludes 0 | Wilcoxon p | A better |
|---|---|---|---|---|---|---|
| radius 0 s | 5 | -0.0640 | ± 0.0210 | **yes** | 0.062 | 0/5 |
| radius 10 s | 5 | -0.0476 | ± 0.0270 | **yes** | 0.062 | 0/5 |
| radius 20 s | 5 | -0.0279 | ± 0.0237 | **yes** | 0.062 | 0/5 |
| radius 30 s | 5 | -0.0150 | ± 0.0133 | **yes** | 0.062 | 0/5 |
| radius 45 s | 5 | -0.0047 | ± 0.0041 | **yes** | 0.062 | 0/5 |
| radius all cameras | 5 | -0.0013 | ± 0.0019 | no | 0.188 | 1/5 |

## E7: two-level (b) − centralized, per p_cross

| Comparison (A − B) | n | Mean Δ F1 | 95% CI (t) | CI excludes 0 | Wilcoxon p | A better |
|---|---|---|---|---|---|---|
| p_cross 0.05 | 5 | -0.0039 | ± 0.0028 | **yes** | 0.062 | 0/5 |
| p_cross 0.1 | 5 | -0.0043 | ± 0.0032 | **yes** | 0.062 | 0/5 |
| p_cross 0.2 | 5 | -0.0077 | ± 0.0084 | no | 0.125 | 1/5 |
| p_cross 0.3 | 5 | -0.0112 | ± 0.0042 | **yes** | 0.062 | 0/5 |
| p_cross 0.4 | 5 | -0.0121 | ± 0.0057 | **yes** | 0.062 | 0/5 |
| p_cross 0.5 | 5 | -0.0113 | ± 0.0041 | **yes** | 0.062 | 0/5 |

## AI City per scene (paired by scene, n = 10)

| Comparison (A − B) | n | Mean Δ F1 | 95% CI (t) | CI excludes 0 | Wilcoxon p | A better |
|---|---|---|---|---|---|---|
| ours − B1_offline | 10 | +0.0096 | ± 0.0120 | no | 0.074 | 8/9 |
| ours − B3_no_correction | 10 | +0.0856 | ± 0.0312 | **yes** | 0.002 | 10/10 |
| ours_two_level − ours | 10 | -0.0008 | ± 0.0031 | no | 0.875 | 1/4 |
| ours_two_level − ours_two_level_a | 10 | +0.0191 | ± 0.0183 | **yes** | 0.010 | 8/10 |

Per-scene pairwise F1 (plan 10.3):

| Scene | Ours | B1 offline | B3 | Two-level (b) |
|---|---|---|---|---|
| scene_061 | 0.800 | 0.782 | 0.706 | 0.800 |
| scene_062 | 0.663 | 0.657 | 0.481 | 0.658 |
| scene_063 | 0.652 | 0.648 | 0.537 | 0.661 |
| scene_064 | 0.719 | 0.690 | 0.631 | 0.719 |
| scene_065 | 0.736 | 0.735 | 0.680 | 0.736 |
| scene_066 | 0.910 | 0.910 | 0.840 | 0.910 |
| scene_067 | 0.808 | 0.831 | 0.771 | 0.801 |
| scene_068 | 0.728 | 0.714 | 0.632 | 0.728 |
| scene_069 | 0.618 | 0.580 | 0.528 | 0.614 |
| scene_070 | 0.750 | 0.741 | 0.721 | 0.750 |

## WILDTRACK test (bootstrap over 125 GT persons, 1,000 resamples)

| Comparison (A − B) | Δ F1 (full data) | 95% bootstrap interval | Interval excludes 0 |
|---|---|---|---|
| ours − B1_offline | -0.0013 | [-0.0076, +0.0062] | no |
| ours − B3_no_correction | +0.0091 | [-0.0186, +0.0363] | no |
| ours − B4_no_constraints | +0.2798 | [+0.2455, +0.3692] | **yes** |
| ours_two_level − ours | +0.0018 | [+0.0000, +0.0043] | no |
