# Discussion of the experiments in train_local_lstm_solutions.ipynb, read by make_local_notebooks.py.
# The values come from the executed solutions notebook (seed 2, 15 epochs, 2 CPU threads); they change
# slightly with the seed and the computer.
SOLUTION_TEXTS = {
    "memory_text": """
**What we found.** With sequences of 30 days, the test NSE drops from 0.89 to 0.80. The melt peaks of
June to August are too low: the model only sees the last month and cannot know how much snow fell during
the winter. The cell state most correlated with SWE reaches |r| = 0.76 instead of 0.94, and the regression
from all cell states explains only 25 % of the variance of SWE (R² = 0.25 instead of 0.87). That cell
mainly follows the season: it is high in every winter, whatever the amount of snow. With 90 days
(NSE 0.87, R² = 0.49), part of the winter fits in the sequence. A snow storage needs sequences that cover
the whole accumulation season.
""",
    "temperature_text": """
**What we found.** Without temperature, the test NSE drops from 0.89 to 0.76. Melt starts too early (April
and May 2014), and the melt peaks are less well reproduced. A cell state still follows SWE (|r| = 0.93,
R² = 0.80). The model gets part of the temperature information from PET, which PREVAH computes from
temperature and radiation, and which is low in winter and high in summer. With precipitation alone, the
snow storage would be much harder to learn.
""",
    "seeds_text": """
**What we found.** With the same data and settings, the test NSE ranges from 0.80 to 0.90 depending on the
seed alone. This spread is as large as most differences found in the other experiments, so a single
run is not enough to compare two setups. Every model has a snow cell (|r| = 0.91 to 0.94), but it is a
different unit each time (10, 2, 1, 19): which unit takes this role is a matter of chance. The mean of the
four simulations (NSE 0.86) is better than the average single model (0.85). This is why ensembles of
models trained with different seeds are commonly used.
""",
    "catchments_text": """
**What we found.**

- **2034 Broye (rain-dominated):** test NSE 0.83. The floods are well timed, but the largest peaks are
  underestimated. There is little snow (SWE below 60 mm). The best cell state rises every winter
  (|r| = 0.72), but the regression from all cell states cannot predict SWE (R² = 0.01): the cell follows
  the season rather than a snowpack, which hardly matters for discharge here.
- **2268 Rhone at Gletsch (glacier):** test NSE 0.93. Discharge is dominated by snow and ice melt in summer.
  A snow cell exists (|r| = 0.86, R² = 0.93). Its correlation is lowered by the SWE reset of
  2 September, which the cell state does not follow. The model has no information on the glacier: it
  learns ice melt from temperature in summer.
- **2355 Landwasser (snow):** test NSE 0.92, snow cell with |r| = 0.92 and R² = 0.97, as for the
  Chamuerabach.
""",
    "units_text": """
**What we found.** With 8 units (about 500 weights), the test NSE is 0.82 and a snow cell still exists
(|r| = 0.86). Training takes less than half the time. With 64 units (about 18,000 weights), training takes
about twice as long and the test NSE is 0.84, not better than with 32 units (0.89). These differences
are within the spread between seeds (experiment C), so one run per size does not show a clear winner. For
one catchment with 24 years of training data, 32 units are enough. Larger models pay off when they are
trained on many catchments at once.
""",
}
