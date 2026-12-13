# Choosing the next experiment · Two-minute walkthrough

**0:00–0:20 · Open the default run**

I'm Abhishek Mandlik. My professional work raised a question about experimental design. When every trial costs time, how do we choose the next setting? I built this independent simulation to compare three strategies on the same budget. Every recipe setting and property score here is synthetic.

**0:20–0:45 · Point to the observations and the band**

These three points are the initial trials. The horizontal axis is a single normalized recipe control. Higher scores are better. The curve is a Gaussian process estimate of the underlying response. The band shows how uncertain that estimate is under the chosen prior. A future measurement also has noise.

**0:45–1:08 · Advance one trial, then complete the budget**

The dotted line marks the next proposal. Expected Improvement weighs how much a setting might improve the current estimate against the probability that it will. Watch how the estimate changes after one observation. Now I'll finish the twelve trials and reveal the two peaks that were hidden from the optimizer.

**1:08–1:40 · Run the ten-seed comparison**

For each seed, all three strategies start with identical observations and share the same noise sequence. Regret measures how far the best setting visited falls short of the reference grid maximum. Median final regret was zero for Bayesian optimization, about 0.018 for Latin hypercube sampling and 0.086 for random sampling. The bands show the middle half of the runs.

**1:40–2:00 · Return to the response curve**

Zero here means reaching the grid benchmark. One smooth function cannot tell us how many real trials we would save. This study uses no proprietary recipes or company data. OpenAI Codex assisted with software, tests and documentation.
