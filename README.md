# Choosing the next experiment

![Median final regret across three sampling strategies](https://abhishekmandlik.github.io/polymer-preview.png)

**Benchmark takeaway:** Random sampling had the lowest median regret in the 12-trial synthetic study. The result ranges overlap across strategies.

[Open the Streamlit demo](https://polymer-experiment-design-hmmulxsh3vc9tauxrencmu.streamlit.app/).

**Abhishek Mandlik · Independent computational demonstration**

Which combination of molding temperature and material flow gives the strongest part when you have only a few trials?

> All measurements and outcomes are synthetic. This independent study uses no company data, manufacturing recipes or internal software.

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

## Inputs and output

- **Molding temperature (180–240 °C)** is the simulated process setting.
- **Melt flow rate (4–20 g/10 min)** represents a choice of material grade. It measures how much material flows through a standard opening in ten minutes under fixed test conditions.
- **Strength** is an illustrative score displayed in points. The simulator combines two smooth peaks, one of which shifts with temperature, and adds Gaussian measurement noise with known standard deviation.

At a fixed 224 °C, melt flow rates of 6, 12 and 18 g/10 min give noise-free scores of 33.2, 72.9 and 29.9 points. This deliberately constructed example shows an intermediate peak and illustrates why the best combination must be explored.

## How the comparison works

Each method starts with the same three trials and receives the same sequence of measurement errors per seed. A Gaussian process estimates the strength surface. The Bayesian strategy chooses each next pair by maximizing Expected Improvement on a 41 × 41 grid. It uses a fixed Matérn 5/2 kernel with unitless length scale 0.15, variance 0.16 and prior mean 0.5, after scaling inputs and scores. The incumbent is the highest posterior mean among sampled settings, with a 0.01 improvement offset. Random sampling and Latin hypercube sampling plan their remaining trials before observing the scores.

## Measured results

Twelve trials, two points of measurement noise (standard deviation), and ten paired runs using seeds 42–51. Regret is the difference between the best score on the grid and the best noise-free score at a visited setting, floored at zero. Lower is better.

| Strategy | 25th percentile | Median final regret | 75th percentile |
|---|---:|---:|---:|
| Bayesian optimization | 2.32 points | 4.82 points | 13.28 points |
| Random sampling | 2.32 points | 3.55 points | 10.37 points |
| Latin hypercube | 1.83 points | 6.92 points | 10.82 points |

Random sampling had the lowest median regret for this simulator and budget. The ranges overlap strongly. Ten runs on one synthetic response surface cannot establish a general ranking or quantify physical trial savings.

## References

- Jones, Schonlau and Welch (1998). [Efficient global optimization of expensive black-box functions](https://doi.org/10.1023/A:1008306431147).
- Rasmussen and Williams (2006). [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/).
- Implementations of [Gaussian process regression](https://scikit-learn.org/stable/modules/gaussian_process.html) and [Latin hypercube sampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.LatinHypercube.html).

## Authorship and licensing

Abhishek Mandlik developed the research question and project brief. AI tools assisted with implementation, tests, experiment execution and documentation. The quantitative findings come from executed synthetic experiments. [Citation metadata](CITATION.cff)

The proposed [MIT license](LICENSE) covers this project's original code, documentation and synthetic outputs. It permits reuse, modification and commercial redistribution with the copyright and permission notices intact. It provides no warranty. [MIT terms](https://opensource.org/license/mit)

Dependencies are installed separately under their own terms. Streamlit uses Apache 2.0, Plotly Python uses MIT, and NumPy, pandas, SciPy and scikit-learn use BSD-3-Clause. Package wheels can bundle components with additional licenses. Anyone redistributing dependencies should retain the applicable licenses and notices from each distribution. The repository includes no dependency wheels.

## Streamlit Community Cloud

After release approval, deploy the repository root on branch `main` with entry point `app.py` and Python 3.11 or 3.14. The pinned Python 3.11 environment is recommended for reproducing the original benchmark. Only `requirements.txt` is needed. No secrets, account checks or external data services are required by the app.

Under **Settings → Sharing → Who can view this app**, select **This app is public and searchable**. Open the direct app URL in a signed-out private browser window, change a control and download a result. Share the direct URL only after that check passes. [Community Cloud sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app) · [Dependency setup](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
