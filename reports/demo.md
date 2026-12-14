# Polymer Experiment Design · Two-minute walkthrough

**0:00–0:25 · Inputs and output**

Suppose we want to mold a stronger plastic part and have only twelve trials. We choose two inputs: the molding temperature and the material grade, represented by melt flow rate. Melt flow rate describes how readily the plastic flows under fixed test conditions. For each pair, the simulator returns a synthetic strength score.

**0:25–0:50 · Strength response**

The first chart estimates strength across both inputs. Each dot is a completed trial, and the diamond marks the next pair. The second chart holds temperature fixed. At 224 degrees Celsius, the simulated score rises as flow rate moves from six to twelve, then falls as it moves to eighteen. We can reveal the hidden curve to check how closely the model has learned this pattern.

**0:50–1:20 · Run a trial**

Click Run next experiment. The simulator returns a noisy strength reading at the suggested pair. The model updates its estimate and proposes a new pair. Bayesian optimization balances two goals: trying settings expected to score well and investigating settings whose scores are still uncertain.

**1:20–2:00 · Compare strategies**

All strategies get the same three initial observations, the same noise sequence for each seed, and the same twelve-trial budget. In this run, random sampling had a median gap to the benchmark of 3.55 points, compared with 4.82 for Bayesian optimization and 6.92 for Latin hypercube sampling. The ranges overlap. These results illustrate experimental design on one simulated response surface. Physical experiments would be needed to validate any manufacturing conclusion.
