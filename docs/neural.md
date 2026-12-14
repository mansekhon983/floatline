# A shared model for tomorrow’s withdrawals

A Friday can be a busy day at one ATM and a quiet one at its neighbour. Each site starts with its own median withdrawal for the last eight matching weekdays. A shared PyTorch network learns how much to adjust that estimate and how uncertain it is. The network has **1,507 parameters**, independent of the number of ATMs. This lets smaller sites contribute training examples without learning a separate model for each location.

## What is known at prediction time

For day `t`, each ATM supplies the 56 complete daily totals ending at `t−1`. The local scale is the larger of the 28-day mean and half the 56-day mean. The longer window limits large ratios after a quiet month. Lag features are divided by this scale and capped at 8. The 28 inputs comprise the following groups.

| Inputs | Count |
| --- | ---: |
| Median of the last four and eight matching weekdays, eight-week mean and standard deviation on that weekday | 4 |
| Yesterday’s deviation from its previous seven matching weekdays, plus the average of that deviation across the network | 2 |
| Fraction of zeros and standard deviation over the full history | 2 |
| Lags of 1, 2, 3, 7, 14, 21 and 28 days | 7 |
| Trailing means over 3, 7, 14 and 56 days | 4 |
| Weekday indicators and a sine/cosine pair for the Gregorian day of month on a 31-day cycle | 9 |

The network-wide feature requires yesterday’s data for every ATM. A missing day fails input validation. A recorded zero stays in the history. If all 56 values are zero, the normalized training target and the returned forecasts default to zero at that site. A reopening after a prolonged closure needs human review.

## Loss and validation

The network uses 32 and 16 hidden units, SiLU activations and 10% dropout after the first activation. It outputs a signed median adjustment and two gap parameters. The final layer starts with a zero median adjustment.

```text
center = weekday_median + adjustment
P10    = center − softplus(left)
P50    = center
P90    = center + softplus(right)
```

Both gaps are positive, so the quantiles stay ordered. For prediction, negative values are clipped to zero and the quantiles are multiplied by the local scale. The resulting interval targets 80% coverage. Actual coverage can drift and is measured separately, before and after [rolling calibration](../floatline/evaluation.py).

For quantile `q` and normalized error `e = actual − prediction`, the pinball loss is `max(q × e, (q − 1) × e)`. Training averages the three losses on the unclipped outputs so a negative forecast still receives a corrective gradient. Model selection uses nonnegative predictions. Local scaling gives quieter sites more influence than a loss in raw units would. Final evaluation reports errors in the original units as well as relative metrics.

The first 56 days supply history. Of the remaining days before the training cutoff, the last 20% rounded down, bounded to 7–84 days, select the checkpoint. For a prefix of 801 days and three ATMs this leaves 661 training days (1,983 examples) and 84 validation days (252 examples). Only training examples are shuffled. AdamW uses a learning rate of 0.004, weight decay of 0.02 and batches of up to 256. Training stops after 10 epochs without a validation improvement or 80 epochs. The best weights stay frozen throughout calibration and testing. Each successive one-day forecast may use the previous day’s realized demand.

## Replay a saved checkpoint

Run this example from the repository root with a complete daily panel. The `train_end` index is exclusive and must leave at least one day for prediction.

```python
from pathlib import Path

import numpy as np

from floatline.data import read_panel
from floatline.neural import fit_predict, predict_next

panel = read_panel(Path("data/tehran.csv"))
checkpoint = Path("build/example.pt")
cut = len(panel.days) - 294
raw, info = fit_predict(panel.values, panel.days, cut, checkpoint=checkpoint)
one = predict_next(checkpoint, panel.values[:cut], panel.days[:cut])
np.testing.assert_allclose(one, raw[0], rtol=1e-5, atol=1e-4)
print(info)
```

The checkpoint stores a format version, site count and model weights. Loading uses `weights_only=True` on CPU. Keep the same site order and units. The low-level function can detect a count mismatch but cannot identify renamed or swapped columns.

`predict_next(..., days=113)` returns 112 historical one-day forecasts followed by tomorrow’s forecast. This requires 168 observed days. Fit an interval correction on the historical rows only, with targets after the training cutoff. The function returns raw predictions and leaves calibration to the caller. With `days=1`, it returns one row per ATM with P10, P50 and P90.

Run `pixi run python -m unittest discover -s tests -p test_neural.py -v` to check checkpoint replay, inactive ATMs, ordering, deterministic fitting and time boundaries. The tests inject a future shock and verify every forecast through the shock date remains unchanged.
