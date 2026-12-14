"""Run with: streamlit run app.py"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import (
    AXIS,
    GRID,
    MFR,
    TEMPERATURE,
    physical,
    METHODS,
    benchmark,
    fit_gp,
    next_trial,
    objective,
    posterior,
    start_run,
    step,
)


st.set_page_config(page_title="Choosing the next experiment", layout="wide")
st.markdown(
    """<style>
.block-container{max-width:1300px;padding-top:2.6rem;padding-bottom:3rem}
h1,h2,h3{font-family:Georgia,serif!important;font-weight:500!important;letter-spacing:-.035em}
h1{font-size:clamp(2.5rem,4vw,4.3rem)!important;line-height:1.05!important}
[data-testid=stSidebar]{border-right:1px solid #d4d9cf}
[data-testid=stSidebar] h2{font-size:1.7rem}
.kicker{color:#227569;font:600 .73rem monospace;letter-spacing:.12em;text-transform:uppercase;margin-bottom:.8rem}
.brand{font:600 1.5rem Georgia;color:#12493e;margin:1rem 0 .5rem}
.note{background:#e8eee5;border-left:3px solid #48775d;padding:.8rem 1rem;font-size:.85rem;line-height:1.5;color:#304b40}
</style>""",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="kicker">Experimental design &nbsp; / &nbsp; Polymer optimization</div>',
    unsafe_allow_html=True,
)
st.caption(
    "Abhishek Mandlik · Independent computational study · AI tools assisted with software, tests and documentation."
)
st.title("Choosing the next experiment")
st.markdown(
    '<div class="note">This independent demonstration uses simulated process settings, material grades and strength measurements. Professional experience motivated the question. No company data, internal software or proprietary recipes are used. The results have no calibrated relationship to a real polymer or manufacturing process.</div>',
    unsafe_allow_html=True,
)
st.write(
    "Imagine choosing a plastic grade and a molding temperature. Each trial takes time, so you have a limited budget to find a combination that produces a strong part."
)
a, b, c = st.columns(3)
a.markdown(
    "**Input 1 · Molding temperature**  \n180–240 °C. The temperature setting used for each simulated trial."
)
b.markdown(
    "**Input 2 · Melt flow rate**  \n4–20 g/10 min. A property used here to choose a material grade. A higher value means more material flows through the test opening in ten minutes under fixed test conditions."
)
c.markdown(
    "**Output · Synthetic strength**  \nA unitless score displayed on a 100-point scale. Higher scores represent stronger parts in the simulation."
)
st.info(
    "Start with three observed trials. Click **Run next experiment** to measure strength at the proposed pair. The model updates after each measurement. Use **Compare equal experiment budgets** to see how the three strategies perform."
)

with st.sidebar:
    st.header("Experiment settings")
    method = st.selectbox("Selection method", METHODS)
    budget = st.slider("Total experiments, including 3 initial trials", 6, 30, 12)
    seed = int(st.number_input("Random seed", min_value=0, max_value=100000, value=42))
    noise = st.slider("Measurement noise (strength points)", 0, 10, 2, 1) / 100
    show_truth = st.checkbox("Reveal synthetic ground truth", value=False)
    st.caption(
        "Changing a setting starts a fresh run. Revealing truth only changes the chart."
    )

settings = (method, budget, seed, noise, 2)
if st.session_state.get("settings") != settings:
    st.session_state.settings = settings
    st.session_state.x, st.session_state.y = start_run(seed, noise)

controls = st.columns(3)
with controls[0]:
    advance = st.button(
        "Run next experiment", disabled=len(st.session_state.x) >= budget
    )
with controls[1]:
    finish = st.button("Complete budget", disabled=len(st.session_state.x) >= budget)
with controls[2]:
    if st.button("Reset"):
        st.session_state.x, st.session_state.y = start_run(seed, noise)

if advance or finish:
    while len(st.session_state.x) < budget:
        st.session_state.x, st.session_state.y = step(
            method, st.session_state.x, st.session_state.y, seed, budget, noise
        )
        if advance:
            break

x, y = np.asarray(st.session_state.x), np.asarray(st.session_state.y)
gp = fit_gp(x, y, noise)
proposal = next_trial(method, x, y, seed, budget, noise) if len(x) < budget else None
metrics = st.columns(3)
metrics[0].metric("Experiments completed", f"{len(x)} / {budget}")
metrics[1].metric("Best measured strength", f"{100 * y.max():.1f} points")
if proposal is None:
    metrics[2].metric("Next trial", "Budget complete")
else:
    temp, flow = physical(proposal)
    metrics[2].metric(
        "Next trial",
        f"{temp:.1f} °C",
        f"Melt flow rate {flow:.1f} g/10 min",
        delta_color="off",
    )

st.subheader("Predicted strength across both inputs")
st.caption(
    "Each color represents a predicted strength score. The dots show completed trials. The orange diamond marks the next suggested pair."
)
mean, _ = posterior(gp, GRID)
t_axis = np.linspace(*TEMPERATURE, len(AXIS))
m_axis = np.linspace(*MFR, len(AXIS))
observed = physical(x)
fig = go.Figure(
    go.Heatmap(
        x=t_axis,
        y=m_axis,
        z=100 * mean.reshape(len(AXIS), -1),
        colorscale="Teal",
        colorbar=dict(title="Strength"),
        hovertemplate="%{x:.1f} °C · %{y:.1f} g/10 min<br>Predicted strength %{z:.1f}<extra></extra>",
    )
)
fig.add_scatter(
    x=observed[:, 0],
    y=observed[:, 1],
    mode="markers",
    name="Completed trials",
    marker=dict(size=10, color="#183834", line=dict(width=1, color="white")),
    customdata=(100 * y),
    hovertemplate="Observed strength %{customdata:.1f}<extra></extra>",
)
if proposal is not None:
    fig.add_scatter(
        x=[temp],
        y=[flow],
        mode="markers",
        name="Next trial",
        marker=dict(symbol="diamond", size=14, color="#d65a24"),
    )
fig.update_layout(
    xaxis_title="Molding temperature (°C)",
    yaxis_title="Melt flow rate (g/10 min)",
    height=390,
    margin=dict(t=35),
    legend=dict(orientation="h"),
)
st.plotly_chart(fig, width="stretch")

st.subheader("Change melt flow rate while holding temperature fixed")
fixed = st.slider("Temperature held fixed (°C)", *TEMPERATURE, 224)
points = np.column_stack([np.full(len(AXIS), (fixed - 180) / 60), AXIS])
mean, std = posterior(gp, points)
response = go.Figure()
response.add_scatter(
    x=m_axis, y=100 * (mean + 1.96 * std), mode="lines", line_width=0, showlegend=False
)
response.add_scatter(
    x=m_axis,
    y=100 * (mean - 1.96 * std),
    mode="lines",
    line_width=0,
    fill="tonexty",
    fillcolor="rgba(8,118,110,0.16)",
    name="95% model interval",
)
response.add_scatter(
    x=m_axis, y=100 * mean, name="Predicted strength", line=dict(color="#08766e")
)
if show_truth:
    response.add_scatter(
        x=m_axis,
        y=100 * objective(points),
        name="Hidden simulator response",
        line=dict(color="#72573d", dash="dash"),
    )
response.update_layout(
    xaxis_title="Melt flow rate (g/10 min)",
    yaxis_title="Strength score (points)",
    height=330,
    margin=dict(t=25),
    legend=dict(orientation="h"),
)
st.plotly_chart(response, width="stretch")
st.caption(
    "Move the temperature slider to compare slices. Turn on Reveal synthetic ground truth in the sidebar to see the simulator's response alongside the estimate. These controls leave the trial budget and results intact."
)

table = pd.DataFrame(
    {
        "Trial": np.arange(1, len(x) + 1),
        "Temperature (°C)": observed[:, 0],
        "Melt flow rate (g/10 min)": observed[:, 1],
        "Observed strength (points)": 100 * y,
    }
)
with st.expander("Experiment log"):
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button(
        "Download observations",
        table.to_csv(index=False),
        "observations.csv",
        "text/csv",
    )

st.header("Compare equal experiment budgets")
st.write(
    "Each repeat gives all three methods the same three initial observations and total "
    "trial budget. Random and Latin hypercube methods preplan their remaining trials. "
    "Changing the budget creates a new Latin hypercube design."
)
repeats = st.select_slider("Paired seed repeats", options=[5, 10, 20], value=10)


@st.cache_data(max_entries=32)
def cached_benchmark(total, error, first_seed, count):
    return benchmark(total, error, range(first_seed, first_seed + count))


if st.button("Run comparison"):
    with st.spinner("Evaluating all three strategies..."):
        st.session_state.comparison = cached_benchmark(budget, noise, seed, repeats)
        st.session_state.comparison_settings = (budget, noise, seed, repeats)

if st.session_state.get("comparison_settings") == (budget, noise, seed, repeats):
    result = st.session_state.comparison
    comparison = go.Figure()
    summary = []
    export = []
    colors = ["#08766e", "#67748a", "#d65a24"]
    for strategy, color in zip(METHODS, colors):
        runs = result[strategy]
        median = np.median(runs, axis=0)
        low, high = np.quantile(runs, [0.25, 0.75], axis=0)
        trials = np.arange(1, budget + 1)
        comparison.add_trace(
            go.Scatter(
                x=trials,
                y=100 * high,
                mode="lines",
                legendgroup=strategy,
                line_width=0,
                showlegend=False,
                hoverinfo="skip",
            )
        )
        comparison.add_trace(
            go.Scatter(
                x=trials,
                y=100 * low,
                mode="lines",
                legendgroup=strategy,
                line_width=0,
                fill="tonexty",
                fillcolor=f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},0.12)",
                showlegend=False,
                hoverinfo="skip",
            )
        )
        comparison.add_trace(
            go.Scatter(
                x=trials,
                y=100 * median,
                name=strategy,
                legendgroup=strategy,
                line=dict(color=color, width=3),
            )
        )
        summary.append(
            {
                "Strategy": strategy,
                "Median final regret": 100 * median[-1],
                "25th percentile": 100 * low[-1],
                "75th percentile": 100 * high[-1],
            }
        )
        for repeat, run in enumerate(runs):
            for trial, regret in enumerate(run, 1):
                export.append(
                    {
                        "strategy": strategy,
                        "seed": seed + repeat,
                        "trial": trial,
                        "regret_points": 100 * regret,
                        "budget": budget,
                        "noise": noise,
                    }
                )
    comparison.update_layout(
        xaxis_title="Experiments completed",
        yaxis_title="Gap to best strength (points)",
        height=350,
        legend=dict(orientation="h", y=1.02, yanchor="bottom"),
    )
    st.plotly_chart(comparison, width="stretch")
    st.caption(
        "Lines show median regret and bands show the middle 50% of repeats. Regret is "
        "the best strength score on the 41 × 41 evaluation grid minus the best noise-free score "
        "at a location tried so far, floored at zero. Hidden truth is used only for scoring."
    )
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    st.download_button(
        "Download comparison",
        pd.DataFrame(export).to_csv(index=False),
        "comparison.csv",
        "text/csv",
    )

with st.expander("Method and research limits"):
    st.write(
        "The GP uses a Matérn 5/2 kernel with length scale 0.15, variance 0.16 and prior "
        "mean 0.5. These hyperparameters stay fixed; the posterior is fitted again after "
        "each observation. EI uses the highest posterior mean at previously tried "
        "locations as its incumbent, with exploration offset 0.01. It searches 1,681 "
        "candidate locations and excludes locations already tried. This is a practical "
        "noise-aware incumbent heuristic, not a full noisy-EI algorithm."
    )
    st.write(
        "This demonstration studies one synthetic function with two inputs. Results "
        "depend on the function, seed, noise and prior. They establish no reduction in "
        "plant trials or accuracy on manufactured parts. A polymer study would need "
        "approved data, feasible manufacturing constraints and independent validation."
    )
    st.write(
        "Source references: [Gaussian processes](https://scikit-learn.org/stable/modules/gaussian_process.html) · "
        "[Latin hypercube sampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.LatinHypercube.html)"
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        for name in (
            "app.py",
            "model.py",
            "requirements.txt",
            "README.md",
            "check_model.py",
            "LICENSE",
            "CITATION.cff",
            "reports/demo.md",
            ".streamlit/config.toml",
        ):
            bundle.writestr(name, (Path(__file__).parent / name).read_bytes())
    st.download_button(
        "Download Python source",
        archive.getvalue(),
        "experiment-demo.zip",
        "application/zip",
    )
