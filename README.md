# M-Lab NDT: statistical analysis

Course project for COE241 (Statistics and Probabilistic Models, UFRJ). The
code analyses 7 087 Internet performance tests (M-Lab NDT, August 2025, 13
clients × 7 servers) and produces the statistical figures and tables used in the report in
`report/`:

1. **Exploratory analysis**: descriptive statistics per client and server,
   histograms, boxplots and scatter plots.
2. **Maximum likelihood**: Normal (RTT), Gamma (throughput) and Binomial
   (packet loss) fits, with histogram and QQ diagnostics.
3. **Bayesian inference**: Normal-Normal, Gamma-Gamma and Beta-Binomial
   conjugate models, a chronological 70/30 train/test split and posterior
   predictive checks.
4. **Hypothesis tests**: likelihood ratio tests between two clients and
   between two servers.

The report itself is written in Portuguese, so are the labels inside figures
and tables; the code and its documentation are in English.

## Running

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

.venv/bin/python -m ndt_analysis   # writes outputs/figures, outputs/tables, outputs/results.json
.venv/bin/python -m pytest         # checks the closed-form results
```

Building the report needs a LaTeX distribution with Portuguese support
(`texlive-lang-portuguese` on Debian/Ubuntu, available by default on Overleaf):

```bash
cd report
pdflatex main.tex && pdflatex main.tex
```

The report imports the generated figures and tables from `outputs/`. Its text
also includes complementary checks on the dataset, such as the Gamma shape
sensitivity check and the time-window comparison for client 10. Numbers in the
narrative are entered manually and must be checked separately if the data change.

## Layout

```
data/                      raw CSV, unchanged
src/ndt_analysis/
    __main__.py            entry point: runs the four steps and writes results.json
    core/                  settings and input data
        config.py          paths, variables and every modelling choice
        data.py            loading, sentinel handling, time ordering, train/test split
    stats/                 statistical methods (pure functions, no file I/O)
        descriptive.py     grouped descriptive statistics
        mle.py             maximum likelihood estimators
        bayes.py           conjugate priors, posteriors and predictive distributions
        hypothesis.py      likelihood ratio tests
        modeling.py        maps each variable to its model, fit and prior
    output/                turning results into report material
        plotting.py        figure builders (no file I/O)
        figures.py         saves each figure as PDF and PNG
        latex.py           table writer (LaTeX + CSV copy)
    steps/                 the four stages of the analysis, run in order by __main__.py
        exploratory.py
        maximum_likelihood.py
        bayesian.py
        hypothesis_testing.py
tests/                     pytest suite, mirroring src/ndt_analysis (core/, stats/, output/)
outputs/                   generated files, one subfolder per format
    figures/pdf/           vector figures used by the report
    figures/png/           the same figures as PNG (200 dpi)
    tables/tex/            LaTeX tables used by the report
    tables/csv/            the same tables as plain CSV (decimal point, no LaTeX markup)
    results.json           main statistical results
report/                    LaTeX source of the report
```

## Design decisions

- **Formulas over optimisers.** Estimators, posterior updates and test
  statistics are written from their closed forms, so the code can be read
  side by side with the derivations in the report. The only numerical step is
  the Gamma shape, the root of `log k - digamma(k) = log(mean) - mean(log)`,
  found with Brent's method.
- **Tests check the algebra.** The suite compares each closed form with an
  independent computation: the LRT statistics against `-2 log Λ` computed
  from scipy log-likelihoods, the predictive moments against scipy's
  distributions, the Gamma MLE against `scipy.stats.gamma.fit`.
- **Invalid readings.** Negative values flag a test direction that did not
  complete. Only those cells become missing; the rest of the row is kept.
- **Priors as pseudo-observations.** Each prior is equivalent to `n0` imaginary
  tests with a reference value `m0` (50 ms, 100 Mbps, 1 %). The weighted mean
  `(n0·m0 + n·sample_mean) / (n0 + n)` gives the posterior mean of μ for
  Normal RTT and of p for Beta-Binomial loss (using equivalent loss fractions).
  For Gamma throughput, the same expression gives the implied mean obtained
  by substituting the posterior mean rate, `k / E[β | data] = k·bn / an`.
  The posterior predictive mean instead integrates over β and equals
  `k·bn / (an − 1)` for `an > 1`, with posterior shape `an` and rate `bn`.
- **No test-set leakage.** The parameter each conjugate model treats as known
  (σ² or k) is estimated on the training set only.
- **Common nuisance parameters in the LRTs** are estimated under H1 (each group
  keeps its own mean or rate), so a difference between groups does not
  inflate σ² or deflate k.
- **Colours** come from a categorical palette checked for colour-vision
  deficiencies (blue/orange for the two clients, aqua/violet for nearby and
  distant servers).
