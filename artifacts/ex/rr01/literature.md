# RR01 literature notes

These notes support `design.md`. A research agent compiled them on 2026-12-01. It checked venues, URLs and abstracts online. Entries marked **[not re-verified]** are cited from memory, and you should check them before quoting.

## Scheduler-induced bias in memory-model data

- **Settles & Meeder (2016).** "A Trainable Spaced Repetition Model for Language Learning." ACL. https://aclanthology.org/P16-1174/
  - Half-life regression (HLR) fit on logged Duolingo data.
  - A live A/B test compared schedulers. It did not randomize intervals.
  - No treatment of logging-policy bias was found.
- **Tabibian et al. (2019).** "Enhancing human learning via spaced repetition optimization." PNAS 116(10). https://pmc.ncbi.nlm.nih.gov/articles/PMC6410796
  - MEMORIZE, evaluated as a "natural experiment" on observational Duolingo data.
  - The authors explicitly call for large-scale interventional experiments.
- **Reddy, Labutov, Banerjee & Joachims (2016).** "Unbounded Human Learning." KDD. https://arxiv.org/abs/1602.07032
  - A queueing model of Leitner. The study randomized the arrival rate, not intervals.
- **Upadhyay, De & Gomez-Rodriguez (2018).** "Deep Reinforcement Learning of Marked Temporal Point Processes." NeurIPS. https://arxiv.org/abs/1805.09360
- **Ye, Su & Cao (2022).** SSP-MMC. KDD. https://github.com/maimemo/ssp-mmc
  - Recall is estimated by pooling identical histories, which only works where the scheduler produced many identical histories.
- **Schill (2026).** "Interpretable Memory Models for Spaced Repetition." arXiv:2610.10548. Preprint, not peer-reviewed.
  - States the narrow-band problem on anki-revlogs-10k directly: a test set from the same band cannot tell which model extrapolates reliably.
  - Its proposed remedy is parsimony, not data collection.
- **Expertium & Ye.** srs-benchmark, https://expertium.github.io/Benchmark.html, and the FSRS algorithm explainer.
  - SInc grows as R falls.
  - Most users' FSRS-6 decay is below 0.2.
- **Anki forums (anecdotal).**
  - FSRS is worse at R > 95% and R < 60%.
  - One user's fitted decay rose from about 0.11 to about 0.35 after they deliberately reviewed at 30–60% R. https://forums.ankiweb.net/t/fixing-low-optimal-retention-bias/68506
- **MaiMemo (2025).** "Memory Algorithm Experiment 2025 (Exp.01)." https://memodocs.maimemo.com/docs/2025_experiment
  - The offline winner (MMX-6) did not win in a live A/B test (about −10% day-30 retention, not significant).
  - The team concludes that A/B testing is necessary.

## Randomized spacing and the cost of early review

- **Cepeda et al. (2006).** Psychological Bulletin. Meta-analysis. **[not re-verified]**
- **Cepeda et al. (2008).** "Spacing effects in learning: A temporal ridgeline of optimal retention." Psychological Science 19(11). https://pubmed.ncbi.nlm.nih.gov/19076480/
  - Gap and test delay were both randomized.
  - The optimal gap is about 20–40% of a 1-week delay and about 5–10% of a 1-year delay.
- **Lindsey, Shroyer, Pashler & Mozer (2014).** Psychological Science 25(3). https://doi.org/10.1177/0956797613504302
  - Model-based personalized review compared with massed and generic spacing.
- **Mozer & Lindsey (2016/2017).** "Predicting and improving memory retention." https://home.cs.colorado.edu/~mozer/Research/Selected%20Publications/reprints/MozerLindsey2017.pdf
- **Pyc & Rawson (2009).** Journal of Memory and Language 60(4).
  - Harder successful retrievals produce better retention.
- **Kang, Lindsey, Mozer & Pashler (2014).** Psychonomic Bulletin & Review. Expanding vs equal-interval schedules. **[not re-verified]**
- **Production practice.** No published randomized-interval exploration was found for Duolingo, MaiMemo, SuperMemo, Quizlet or Anki. Only scheduler A/B tests and interval fuzz.

## Off-policy logging and evaluation

- **Li, Chu, Langford & Wang (2011).** WSDM. https://arxiv.org/abs/1003.5956
  - A uniform random bucket allows unbiased replay evaluation.
- **Bottou et al. (2013).** "Counterfactual reasoning and learning systems." JMLR 14. https://jmlr.org/papers/v14/bottou13a.html
- **Dudík, Langford & Li (2011).** Doubly robust estimators. ICML. https://arxiv.org/abs/1103.4601
- **Swaminathan & Joachims (2015).** Counterfactual risk minimization. JMLR 16. https://jmlr.org/papers/v16/swaminathan15a.html
- **Schnabel et al. (2016).** "Recommendations as treatments." ICML. https://arxiv.org/abs/1602.05352
  - IPS-weighted evaluation of predictions under selection bias.
- **Agarwal et al. (2016).** Decision Service. https://arxiv.org/abs/1606.03966
  - Log the propensity of the action the algorithm actually chose.
  - With zero exploration probability, some policies cannot be evaluated.
  - Join delayed outcomes over a fixed window.

## Optimal design and active learning

- **Cavagnaro, Myung, Pitt & Kujala (2010).** Adaptive design optimization (ADO). Neural Computation 22(4). **[DOI not re-verified]**
- **Cavagnaro, Pitt & Myung (2011).** Psychonomic Bulletin & Review. https://pmc.ncbi.nlm.nih.gov/articles/PMC3289091
  - ADO discriminated retention models better than random designs did.
- **Ford, Torsney & Wu (1992).** JRSS-B. Locally D-optimal designs for two-parameter binary GLMs use two points, at p ≈ 0.18 and p ≈ 0.82 for the logit model. Verified through secondary sources only.
- **Beygelzimer, Dasgupta & Langford (2009).** Importance-weighted active learning. ICML. https://arxiv.org/abs/0812.4952
  - Querying with a known propensity that has a floor stays consistent.
- **Dasgupta (2011)** and **Dasgupta & Hsu (2008).** Sampling bias in uncertainty sampling.
- **Farquhar, Gal & Rainforth (2021).** ICLR. https://arxiv.org/abs/2101.11665
  - Corrects the bias in risk estimates from actively selected data.

## Covariate shift and metrics

- **Shimodaira (2000).** J. Statistical Planning and Inference 90(2). Importance-weighted likelihood.
- **Gneiting & Raftery (2007).** JASA. Strictly proper scoring rules. **[not re-verified]**

## Derived results used in the design (agent computation, checked against `rr01_report.py`)

- **Fisher information about ln S from one Bernoulli recall:**
  - For an exponential curve, it peaks at R ≈ 0.20.
  - For the FSRS-6 power curve with decay 0.154, it peaks at R ≈ 0.84.
  - The report measured a peak at R ≈ 0.8 for the median user's decay of 0.19.
- **Joint (ln S, decay):** the locally D-optimal design puts weight near R ≈ 0.88 and at the longest lag allowed. The curve's shape is therefore identified by late observations.
- **Sample size for evaluation:** calibration to ±2 pp (95%) in one R bin needs about 860 reviews at p ≈ 0.9 and about 2,000 at p ≈ 0.7.
