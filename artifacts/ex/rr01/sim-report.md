# RR01 v2: early insertion vs randomized interval assignment (723 users, past-only eligibility)

E1: p=0.02 per review answered, cap 10/day; E2: q=0.02 of passed graduated reviews randomized.

                             policy  R_fsrs  lapse  d_lapse_vs_sched  share_R_gt_095  share_R_lt_07  thin_cells  late_mature  surprisal_bits  fisher_lnS  fisher_decay  entropy_fsrs  rwkv_subset  R_fsrs_sub  R_rwkv_sub  entropy_rwkv_sub  disagree_sub  d_reviews  d_lapses  d_meanR  floor_binds
            ordinary (as scheduled)  0.8773 0.1227               NaN          0.3593         0.0941      0.0183       0.0151          4.7162      0.0459        0.6506        0.4357          NaN         NaN         NaN               NaN           NaN        NaN       NaN      NaN          NaN
         E1 uniform early insertion  0.9409 0.0591               NaN          0.6135         0.0154      0.0310       0.0213          4.7259      0.0325        0.1466        0.2712       0.4973      0.9469      0.9353            0.2917        0.7847     0.4994    0.0006   0.0027          NaN
                   E2 m~logU[0.5,2]  0.9057 0.0943            0.0025          0.3581         0.0252      0.0430       0.0290          5.0275      0.0463        0.2267        0.4003       0.6963      0.9080      0.9077            0.3803        0.6663     0.0151    0.0010  -0.0010          NaN
                  E2 m~logU[0.25,4]  0.8990 0.1010            0.0091          0.3792         0.0442      0.0624       0.0441          5.1112      0.0457        0.3030        0.4080       0.6963      0.9013      0.8999            0.3921        0.6746    -0.0265    0.0070  -0.0038          NaN
                E2 late m~logU[1,3]  0.8707 0.1293            0.0375          0.2141         0.0599      0.0905       0.0616          5.4269      0.0545        0.3832        0.4974       0.6963      0.8734      0.8768            0.4603        0.6616    -0.2842    0.0139  -0.0070          NaN
             E2 early m~logU[1/3,1]  0.9339 0.0661           -0.0257          0.5276         0.0091      0.0168       0.0099          4.7154      0.0375        0.1479        0.3109       0.6963      0.9357      0.9307            0.3126        0.6777     0.2353    0.0003   0.0022          NaN
E2 m~logU[0.25,4], FSRS R floor 0.6  0.9000 0.1000            0.0082          0.3792         0.0441      0.0624       0.0441          5.1113      0.0458        0.2949        0.4078       0.6963      0.9021      0.9006            0.3917        0.6744        NaN       NaN      NaN       0.0124

E1 pool per user-day (past-only proxy) q10/50/90: [43.0, 510.0, 2820.0]; inserts/day q10/50/90: [0.22, 1.8, 7.5], mean 2.80; cap binds 5.6%
E2: proxy interval / actual next interval (where the card was reviewed again), median 1.00, q10/q90 [0.29, 4.0]

ordinary cell density (%), maturity x t/S:
         <0.25  0.25-0.5  0.5-0.8  0.8-1.25  1.25-2   2-4    >4
S<1d      0.00      0.00     0.00      0.68    1.36  2.68  9.12
1-7d      1.12      2.92     3.62      4.11    4.53  5.00  4.06
7-30d     4.74      5.63     4.39      3.67    2.76  2.03  1.49
30-90d    6.72      3.69     2.25      1.56    0.96  0.73  0.39
90-365d   6.70      2.75     1.38      0.87    0.48  0.29  0.09
>365d     5.55      1.10     0.36      0.15    0.06  0.02  0.00

user-clustered bootstrap (400 resamples of users), point [95% CI], policy-weighted per observation:
                    policy  users                  R_fsrs              thin_cells             late_mature              fisher_lnS            fisher_decay
   ordinary (as scheduled)    723 0.8773 [0.8654, 0.8866] 0.0183 [0.0147, 0.0222] 0.0151 [0.0125, 0.0185] 0.0459 [0.0435, 0.0486] 0.6506 [0.5490, 0.7688]
E1 uniform early insertion    723 0.9409 [0.9360, 0.9455] 0.0310 [0.0253, 0.0368] 0.0213 [0.0165, 0.0272] 0.0325 [0.0307, 0.0344] 0.1466 [0.1266, 0.1752]
          E2 m~logU[0.5,2]    723 0.9057 [0.8962, 0.9132] 0.0430 [0.0366, 0.0499] 0.0290 [0.0228, 0.0356] 0.0463 [0.0435, 0.0495] 0.2267 [0.1834, 0.2821]
         E2 m~logU[0.25,4]    723 0.8990 [0.8896, 0.9067] 0.0624 [0.0547, 0.0703] 0.0441 [0.0377, 0.0509] 0.0457 [0.0430, 0.0486] 0.3030 [0.2459, 0.3696]
       E2 late m~logU[1,3]    723 0.8707 [0.8591, 0.8806] 0.0905 [0.0780, 0.1024] 0.0616 [0.0513, 0.0732] 0.0545 [0.0512, 0.0582] 0.3832 [0.2996, 0.4802]
    E2 early m~logU[1/3,1]    723 0.9339 [0.9273, 0.9399] 0.0168 [0.0127, 0.0206] 0.0099 [0.0066, 0.0143] 0.0375 [0.0351, 0.0403] 0.1479 [0.1225, 0.1794]
