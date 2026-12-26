# Evaluation protocol

1. Consider a decision at each full UTC hour t. Use the previous 24 hours ending just before t. Assign a positive label if the observed long-channel maximum in [t, t + 24 h) reaches 0.00001 W/m². Reject rows with inadequate future coverage, incomplete input bins or nonfinite features.
2. Fit on 23,493 hours from 2012–2014. Reserve 7,328 hours from 2015 for validation and 7,638 hours from 2016 for testing. Remove the 24 hourly origins before each boundary to keep labels clear of the next split. Later forecasts can still use earlier history.
3. Select the CNN epoch using validation ROC-AUC. For each method maximize validation balanced accuracy, break ties with F1, then take the median winning threshold. Apply the [frozen values](../models/thresholds.json) to test scores. The constant model alerts every hour.
4. Report ROC-AUC, average precision (labelled PR-AUC in the artifact), recall, specificity and F1. For probability models include Brier score and ten-bin expected calibration error. Rows overlap heavily. The row permutation diagnostic ignores temporal dependence, so it cannot establish independent significance.
5. For each eligible M1.0+ episode require 12 or more observed decisions in the preceding 24 hours. Count at least one alert in that interval as a warning. Use the earliest to compute lead. Consecutive hourly alerts form a run. A run with no overlap with an eligible pre-event window is a false alarm. Hourly labels may also be positive during an ongoing episode.

The app can replay different thresholds and export event-level outcomes. Only the original cuts apply to the published comparison. Treat all adjustments made after viewing test results as exploratory.
