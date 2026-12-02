# RR01 v2: early insertion vs randomized interval assignment (723 users, past-only eligibility)

E1: p=0.02 per review answered, cap 10/day; E2: q=0.02 of passed graduated reviews randomized.

                             policy  R_fsrs  lapse  d_lapse_vs_sched  share_R_gt_095  share_R_lt_07  thin_cells  late_mature  surprisal_bits  fisher_lnS  fisher_decay  entropy_fsrs  rwkv_subset  R_fsrs_sub  R_rwkv_sub  entropy_rwkv_sub  disagree_sub  d_reviews  d_lapses  d_meanR  floor_binds
            ordinary (as scheduled)  0.8774 0.1226               NaN          0.3589         0.0941      0.0182       0.0152          4.7161      0.0459        0.6514        0.4357          NaN         NaN         NaN               NaN           NaN        NaN       NaN      NaN          NaN
         E1 uniform early insertion  0.9335 0.0665               NaN          0.6075         0.0302      0.0259       0.0191          4.6914      0.0329        0.2751        0.2830       0.5102      0.9379      0.9283            0.3100        0.7701     0.4551    0.0093   0.0027          NaN
                   E2 m~logU[0.5,2]  0.9100 0.0900            0.0020          0.4185         0.0339      0.0370       0.0225          4.8466      0.0435        0.2806        0.3771       0.6956      0.9116      0.9105            0.3624        0.6659     0.0150    0.0083  -0.0009          NaN
                  E2 m~logU[0.25,4]  0.9041 0.0959            0.0079          0.4326         0.0490      0.0510       0.0362          4.9512      0.0430        0.3448        0.3837       0.6956      0.9058      0.9032            0.3731        0.6763    -0.0244    0.0123  -0.0037          NaN
                E2 late m~logU[1,3]  0.8767 0.1233            0.0353          0.2760         0.0680      0.0743       0.0518          5.1952      0.0517        0.4440        0.4702       0.6956      0.8786      0.8804            0.4382        0.6642    -0.2837    0.0089  -0.0069          NaN
             E2 early m~logU[1/3,1]  0.9374 0.0626           -0.0255          0.5779         0.0151      0.0142       0.0077          4.6136      0.0347        0.1816        0.2900       0.6956      0.9388      0.9332            0.2975        0.6773     0.2575    0.0011   0.0023          NaN
E2 m~logU[0.25,4], FSRS R floor 0.6  0.9057 0.0943            0.0062          0.4326         0.0489      0.0510       0.0362          4.9512      0.0432        0.3219        0.3835       0.6956      0.9073      0.9048            0.3725        0.6760        NaN       NaN      NaN       0.0176

E1 pool per user-day (past-only proxy) q10/50/90: [24.0, 474.0, 3082.0]; inserts/day q10/50/90: [0.22, 1.8, 7.5], mean 2.80; cap binds 5.6%
E2: proxy interval / actual next interval (where the card was reviewed again), median 1.00, q10/q90 [1.0, 3.21]
real scheduled interval mode. proxy / real interval, E2 opportunities q10/50/90: [0.38, 1.25, 4.56]; E1 candidates: [0.32, 1.05, 3.5]

ordinary cell density (%), maturity x t/S:
         <0.25  0.25-0.5  0.5-0.8  0.8-1.25  1.25-2   2-4    >4
S<1d      0.00      0.00     0.00      0.67    1.37  2.67  9.11
1-7d      1.12      2.89     3.62      4.13    4.56  5.01  4.07
7-30d     4.77      5.65     4.37      3.65    2.76  2.02  1.47
30-90d    6.72      3.68     2.27      1.53    0.96  0.74  0.38
90-365d   6.69      2.70     1.39      0.90    0.46  0.30  0.09
>365d     5.56      1.12     0.37      0.16    0.06  0.01  0.00

user-clustered bootstrap (400 resamples of users), point [95% CI], policy-weighted per observation:
                    policy  users                  R_fsrs              thin_cells             late_mature              fisher_lnS            fisher_decay
   ordinary (as scheduled)    723 0.8774 [0.8655, 0.8866] 0.0182 [0.0147, 0.0220] 0.0152 [0.0125, 0.0185] 0.0459 [0.0435, 0.0486] 0.6514 [0.5515, 0.7700]
E1 uniform early insertion    723 0.9335 [0.9287, 0.9384] 0.0259 [0.0219, 0.0302] 0.0191 [0.0161, 0.0226] 0.0329 [0.0312, 0.0346] 0.2751 [0.2263, 0.3301]
          E2 m~logU[0.5,2]    723 0.9100 [0.9015, 0.9165] 0.0370 [0.0302, 0.0440] 0.0225 [0.0186, 0.0269] 0.0435 [0.0409, 0.0463] 0.2806 [0.2325, 0.3455]
         E2 m~logU[0.25,4]    723 0.9041 [0.8956, 0.9106] 0.0510 [0.0433, 0.0589] 0.0362 [0.0311, 0.0416] 0.0430 [0.0405, 0.0457] 0.3448 [0.2864, 0.4199]
       E2 late m~logU[1,3]    723 0.8767 [0.8665, 0.8848] 0.0743 [0.0624, 0.0866] 0.0518 [0.0441, 0.0598] 0.0517 [0.0487, 0.0550] 0.4440 [0.3605, 0.5467]
    E2 early m~logU[1/3,1]    723 0.9374 [0.9308, 0.9428] 0.0142 [0.0111, 0.0175] 0.0077 [0.0059, 0.0097] 0.0347 [0.0325, 0.0371] 0.1816 [0.1505, 0.2236]
