# RR01 E2 policy analysis (real scheduled intervals, 723 users)

## A. Integer intervals from log-uniform multipliers: realized symmetry

mean log2(t/base) = 0 and p_shorter = p_longer for a symmetric design.

   width  base_ivl       rounding  mean_log2_ratio  p_shorter  p_same  p_longer  min_t  max_t
 [0.5,2]         1        nearest           0.2075      0.000   0.793     0.207      1      2
 [0.5,2]         1 log-stochastic           0.2501      0.000   0.750     0.250      1      2
 [0.5,2]         2        nearest          -0.0529      0.292   0.369     0.340      1      4
 [0.5,2]         2 log-stochastic           0.0019      0.249   0.397     0.354      1      4
 [0.5,2]         3        nearest           0.0298      0.368   0.243     0.390      2      6
 [0.5,2]         3 log-stochastic           0.0007      0.354   0.249     0.397      1      6
 [0.5,2]         4        nearest          -0.0161      0.405   0.182     0.414      2      8
 [0.5,2]         4 log-stochastic          -0.0014      0.397   0.184     0.419      2      8
 [0.5,2]         6        nearest          -0.0080      0.438   0.120     0.442      3     12
 [0.5,2]         6 log-stochastic          -0.0009      0.434   0.121     0.444      3     12
 [0.5,2]        10        nearest          -0.0039      0.464   0.073     0.463      5     20
 [0.5,2]        10 log-stochastic          -0.0013      0.463   0.073     0.464      5     20
 [0.5,2]        30        nearest          -0.0010      0.488   0.024     0.488     15     60
 [0.5,2]        30 log-stochastic          -0.0007      0.488   0.024     0.487     15     60
[0.25,4]         1        nearest           0.4721      0.000   0.647     0.353      1      4
[0.25,4]         1 log-stochastic           0.4984      0.000   0.626     0.374      1      4
[0.25,4]         2        nearest           0.1033      0.393   0.184     0.423      1      8
[0.25,4]         2 log-stochastic           0.1316      0.372   0.197     0.430      1      8
[0.25,4]         3        nearest          -0.0038      0.434   0.121     0.445      1     12
[0.25,4]         3 log-stochastic           0.0251      0.427   0.124     0.449      1     12
[0.25,4]         4        nearest          -0.0283      0.452   0.091     0.458      1     16
[0.25,4]         4 log-stochastic           0.0020      0.447   0.093     0.460      1     16
[0.25,4]         6        nearest           0.0169      0.467   0.060     0.473      2     24
[0.25,4]         6 log-stochastic           0.0031      0.465   0.061     0.474      1     24
[0.25,4]        10        nearest           0.0058      0.482   0.037     0.482      3     40
[0.25,4]        10 log-stochastic           0.0006      0.481   0.037     0.482      2     40
[0.25,4]        30        nearest           0.0001      0.494   0.012     0.493      8    120
[0.25,4]        30 log-stochastic          -0.0004      0.494   0.012     0.493      7    120

## B/C. Risk at the observation by policy (eligible = base ivl >= a; log-stochastic rounding)

d_lapse_pp: change in P(observation answered Again), percentage points per assignment, vs the scheduled interval.

            policy  eligible_share  R_at_obs  d_lapse_pp  p95_d_lapse_pp  share_R_lt_07  late_mature   thin  t_gt_365  t_gt_730  latency_median_d
           [0.5,2]           0.997    0.9098        0.21             5.2         0.0341       0.0226 0.0365    0.0370    0.0149              12.0
          [0.25,4]           0.844    0.9068        0.79            11.0         0.0445       0.0427 0.0596    0.0546    0.0243              18.0
[0.25,4] cap +365d           0.844    0.9073        0.74            10.7         0.0432       0.0399 0.0587    0.0561    0.0182              18.0
[0.25,4] cap +180d           0.844    0.9078        0.69            10.3         0.0419       0.0368 0.0514    0.0445    0.0162              18.0
 [0.5,2] cap +180d           0.997    0.9099        0.20             5.1         0.0339       0.0221 0.0366    0.0377    0.0137              12.0

### by base interval band (days)

            policy base_ivl  share_of_opps  R_sched  R_assigned  d_lapse_pp  d_lapse_pp_if_longer  p95_d_lapse_pp  max_assigned_d  median_latency_d
           [0.5,2]      2-3         0.1539    0.896       0.894        0.24                  2.28             5.7               6               3.0
           [0.5,2]      4-6         0.1568    0.907       0.905        0.22                  2.19             5.3              12               5.0
           [0.5,2]     7-30         0.3777    0.919       0.916        0.21                  2.06             5.0              60              14.0
           [0.5,2]    31-90         0.1727    0.918       0.916        0.20                  2.03             5.0             180              50.0
           [0.5,2]   91-180         0.0662    0.911       0.909        0.19                  2.13             5.1             360             125.0
           [0.5,2]  181-365         0.0384    0.907       0.905        0.20                  2.19             5.1             730             249.0
           [0.5,2]  366-730         0.0210    0.904       0.902        0.18                  2.14             4.9            1454             499.0
           [0.5,2]     >730         0.0132    0.903       0.901        0.21                  2.14             5.1           36500            1152.0
          [0.25,4]      4-6         0.1854    0.907       0.899        0.81                  4.77            11.4              24               5.0
          [0.25,4]     7-30         0.4464    0.919       0.911        0.80                  4.53            10.8             120              14.0
          [0.25,4]    31-90         0.2041    0.918       0.910        0.79                  4.45            10.9             360              50.0
          [0.25,4]   91-180         0.0783    0.911       0.903        0.76                  4.66            10.9             719             125.0
          [0.25,4]  181-365         0.0454    0.907       0.899        0.79                  4.79            11.0            1459             248.0
          [0.25,4]  366-730         0.0249    0.904       0.897        0.73                  4.68            10.4            2902             502.0
          [0.25,4]     >730         0.0155    0.903       0.895        0.79                  4.66            10.7           36500            1197.0
[0.25,4] cap +365d      4-6         0.1854    0.907       0.899        0.81                  4.77            11.4              24               5.0
[0.25,4] cap +365d     7-30         0.4464    0.919       0.911        0.80                  4.53            10.8             120              14.0
[0.25,4] cap +365d    31-90         0.2041    0.918       0.910        0.79                  4.45            10.9             360              50.0
[0.25,4] cap +365d   91-180         0.0783    0.911       0.904        0.68                  4.35            10.3             544             127.0
[0.25,4] cap +365d  181-365         0.0454    0.907       0.904        0.35                  2.95             7.0             730             256.0
[0.25,4] cap +365d  366-730         0.0249    0.904       0.903        0.12                  1.69             4.0            1092             515.0
[0.25,4] cap +365d     >730         0.0155    0.903       0.903        0.04                  0.85             2.1           36500            1104.0
[0.25,4] cap +180d      4-6         0.1854    0.907       0.899        0.81                  4.77            11.4              24               5.0
[0.25,4] cap +180d     7-30         0.4464    0.919       0.911        0.80                  4.53            10.8             120              14.0
[0.25,4] cap +180d    31-90         0.2041    0.918       0.911        0.74                  4.28            10.5             270              51.0
[0.25,4] cap +180d   91-180         0.0783    0.911       0.908        0.32                  2.81             6.8             360             129.0
[0.25,4] cap +180d  181-365         0.0454    0.907       0.906        0.12                  1.70             4.1             545             257.0
[0.25,4] cap +180d  366-730         0.0249    0.904       0.904        0.03                  0.92             2.2             908             513.0
[0.25,4] cap +180d     >730         0.0155    0.903       0.903        0.01                  0.44             1.1           36500            1059.0
 [0.5,2] cap +180d      2-3         0.1539    0.896       0.894        0.24                  2.28             5.7               6               3.0
 [0.5,2] cap +180d      4-6         0.1568    0.907       0.905        0.22                  2.19             5.3              12               5.0
 [0.5,2] cap +180d     7-30         0.3777    0.919       0.916        0.21                  2.06             5.0              60              14.0
 [0.5,2] cap +180d    31-90         0.1727    0.918       0.916        0.20                  2.03             5.0             180              50.0
 [0.5,2] cap +180d   91-180         0.0662    0.911       0.909        0.19                  2.13             5.1             360             125.0
 [0.5,2] cap +180d  181-365         0.0384    0.907       0.906        0.12                  1.70             4.1             545             257.0
 [0.5,2] cap +180d  366-730         0.0210    0.904       0.904        0.03                  0.92             2.2             908             513.0
 [0.5,2] cap +180d     >730         0.0132    0.903       0.903        0.01                  0.44             1.1           36500            1059.0

## D. Cost over 365 and 1095 days after the assignment, per assignment (FSRS-6 user parameters, common random numbers)

Units: d_reviews = change in the expected number of answers to the assigned card (reviews + relearning steps) in the horizon (365 or 1095 days) after the assignment answer; d_lapses = change in expected Again answers of that card in that window; d_meanR_pp = change in the card's time-averaged recall probability over the window (percentage points). Difference vs the same card at its real scheduled interval; DR 0.9 (interval = S) after the observation in both arms. ± = 95% Monte Carlo interval.

            policy  horizon_d       d_reviews        d_lapses      d_meanR_pp  base_reviews  base_lapses d_lapses ivl<=30 d_lapses 31-180 d_lapses >180
           [0.5,2]        365 -0.0189 ±0.0113 -0.0007 ±0.0019 -0.0552 ±0.0087        10.812       1.0473          +0.0018         -0.0033       -0.0163
 [0.5,2] cap +180d        365 -0.0208 ±0.0107 -0.0006 ±0.0019 -0.0600 ±0.0083        10.812       1.0473          +0.0018         -0.0033       -0.0151
          [0.25,4]        365 -0.1092 ±0.0206 -0.0069 ±0.0030 -0.2554 ±0.0197         9.606       0.9159          +0.0013         -0.0222       -0.0189
[0.25,4] cap +365d        365 -0.1156 ±0.0197 -0.0068 ±0.0029 -0.2637 ±0.0187         9.606       0.9159          +0.0013         -0.0208       -0.0213
[0.25,4] cap +180d        365 -0.0826 ±0.0162 -0.0034 ±0.0026 -0.1979 ±0.0145         9.606       0.9159          +0.0013         -0.0113       -0.0127
           [0.5,2]       1095 -0.0120 ±0.0151 +0.0014 ±0.0031 -0.0297 ±0.0067        21.464       2.1032          +0.0032         -0.0031       -0.0014
 [0.5,2] cap +180d       1095 -0.0066 ±0.0143 +0.0018 ±0.0030 -0.0194 ±0.0050        21.464       2.1032          +0.0032         -0.0031       +0.0045
          [0.25,4]       1095 -0.0703 ±0.0244 -0.0002 ±0.0037 -0.1559 ±0.0157        19.725       1.9032          +0.0070         -0.0047       -0.0379
[0.25,4] cap +365d       1095 -0.0391 ±0.0219 +0.0033 ±0.0036 -0.0958 ±0.0102        19.725       1.9032          +0.0070         -0.0044       +0.0007
[0.25,4] cap +180d       1095 -0.0209 ±0.0205 +0.0046 ±0.0033 -0.0582 ±0.0078        19.725       1.9032          +0.0070         +0.0018       -0.0035

### Denominators (each user's last 180 days)

     passes_per_active_day  reviews_per_active_day  active_share
0.1                   1.00                   17.50          0.02
0.5                  25.60                   86.80          0.23
0.9                 109.24                  276.18          0.81

## E. Pilot yield and precision of the expansion criterion

Simulated pilots: N users drawn from the 723, W weeks, q = 2% of eligible passes (each user's recent rate and active-day share), [0.5,2], log-stochastic rounding. An assignment is observed if its assigned interval ends before the assessment day. Outcome = Again at the observation, drawn from FSRS-6. Criterion statistic: excess lapse rate of lengthened assignments (m > 1) over shadow controls of the same users at their scheduled interval (controls = all eligible passes not assigned, observed under the same rule). 95% CI half-width from a user bootstrap.

 users  weeks  observed_assignments  observed_lengthened  excess_lapse_pp  ci95_halfwidth_pp
    30      4                   180                   77             1.98               6.60
    30      8                   406                  186             1.66               3.92
    30     12                   706                  327             2.76               3.13
    50      4                   287                  115             2.00               5.98
    50      8                   805                  358             2.50               3.19
    50     12                  1343                  617             2.30               2.39
   100      4                   615                  251             3.33               3.94
   100      8                  1578                  707             2.59               2.34
   100     12                  2572                 1165             2.34               1.77
   200      4                  1210                  515             1.99               2.68
   200      8                  3300                 1444             2.46               1.67
   200     12                  5087                 2354             2.29               1.30
