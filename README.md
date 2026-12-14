# Choosing the next experiment

**Abhishek Mandlik · Independent computational demonstration**

Can a Gaussian process guide a small experimental budget toward a high property score more reliably than random or space-filling trials?

> All controls, scores and observations are synthetic. Professional experience motivated the question. This independent implementation uses no company data, proprietary recipes or internal software and has no calibrated relationship to a real polymer or manufacturing process.

![Three initial observations and the next proposed experiment](reports/screenshots/experiment.png)

## Run and reproduce

Use Python 3.11. From the repository root:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_model.py
python -m streamlit run app.py
```

Start with the default seed 42, budget 12 and noise standard deviation 0.02. Advance one experiment, complete the budget, then reveal the hidden function. Select **Run comparison** with ten paired repeats. The downloads contain observations, per-trial regret and the Python source. [Two-minute walkthrough](reports/demo.md)

## What the optimizer sees

Each trial measures a dimensionless property at a normalized recipe setting between 0 and 1. The simulator adds zero-mean Gaussian noise with known standard deviation to

$$
f(x)=0.25+0.42e^{-((x-0.27)/0.14)^2}+0.65e^{-((x-0.77)/0.09)^2}+0.045\sin(14x).
$$

Each method starts from the same three Latin hypercube observations and receives the same sequence of measurement errors per seed. Random and Latin hypercube baselines preplan their remaining trials in the continuous domain. The latter stratifies the remaining budget separately from the initial design.

Bayesian optimization updates the GP posterior after each observation. The prior mean is 0.5, with Matérn 5/2 covariance, variance 0.16 and length scale 0.15. The diagonal adds the known noise variance and a numerical jitter of 10⁻⁹. Hyperparameters stay fixed. Let d be posterior mean minus the highest posterior mean at a sampled location minus 0.01. With latent standard deviation s, standard normal density φ and cumulative distribution Φ, the acquisition is

$$
EI=d\Phi(d/s)+s\phi(d/s).
$$

As s approaches zero, EI approaches max(d, 0). Selection maximizes EI over unused positions on a 501-point grid. This incumbent heuristic simplifies noisy optimization. The posterior band is pointwise uncertainty about the latent score conditional on the fixed prior.

## Measured comparison

Twelve trials, noise SD 0.02 and seeds 42–51. Simple regret is the grid maximum minus the best noise-free score among locations tried so far, floored at zero. Lower is better. Hidden truth is available only to the simulator, evaluator and optional chart.

| Strategy | 25th percentile | Median final regret | 75th percentile |
|---|---:|---:|---:|
| Bayesian optimization | 0 | 0 | 0.000034 |
| Random sampling | 0.029623 | 0.085763 | 0.188004 |
| Latin hypercube | 0.001660 | 0.018057 | 0.047487 |

![Paired comparison of simple regret](reports/screenshots/comparison.png)

The grid-based optimizer often reached the reference maximum. Zero regret also includes continuous locations that exceed the grid maximum. The bands describe the middle half of runs. Ten seeds, one smooth function, one control and a fixed prior limit generalization. The gap between strategies cannot establish savings in physical experiments. Simple regret measures the best location visited, even when noise prevents the experimenter from identifying it.

## References

- Jones, Schonlau and Welch (1998). [Efficient global optimization of expensive black-box functions](https://doi.org/10.1023/A:1008306431147).
- Rasmussen and Williams (2006). [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/).
- Implementations of [Gaussian process regression](https://scikit-learn.org/stable/modules/gaussian_process.html) and [Latin hypercube sampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.LatinHypercube.html).

## Authorship and licensing

Abhishek Mandlik developed the research question and project brief. OpenAI Codex assisted with implementation, tests, experiment execution and documentation. The quantitative findings come from executed synthetic experiments. [Citation metadata](CITATION.cff)

The proposed [MIT license](LICENSE) covers this project's original code, documentation and synthetic outputs. It permits reuse, modification and commercial redistribution with the copyright and permission notices intact. It provides no warranty. [MIT terms](https://opensource.org/license/mit)

Dependencies are installed separately under their own terms. Streamlit uses Apache 2.0, Plotly Python uses MIT, and NumPy, pandas, SciPy and scikit-learn use BSD-3-Clause. Package wheels can bundle components with additional licenses. Anyone redistributing dependencies should retain the applicable licenses and notices from each distribution. The repository includes no dependency wheels.

## Streamlit Community Cloud

After release approval, deploy the repository root on branch `main` with entry point `app.py` and Python 3.11 or 3.14. The pinned Python 3.11 environment is recommended for reproducing the original benchmark. Only `requirements.txt` is needed. No secrets, account checks or external data services are required by the app.

Under **Settings → Sharing → Who can view this app**, select **This app is public and searchable**. Open the direct app URL in a signed-out private browser window, change a control and download a result. Share the direct URL only after that check passes. [Community Cloud sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app) · [Dependency setup](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
