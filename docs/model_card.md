# Model card

I tested four hourly M1.0+ warning rules. Climatology always returns the training fraction of positive hours. Persistence ranks by the previous day’s highest log10 long-channel flux. Boosting uses 250 histogram-based trees on intensity, variability, slope, threshold duration and the ratio of short to long flux. The CNN takes a 4 × 48 tensor of half-hour log means and maxima. I fit channel statistics on training windows only.

The CNN has 31,969 parameters. It uses three convolution blocks, average and max pooling and a dropout head. AdamW trained on CPU with seed 42. Maximum validation ROC-AUC selected epoch 2. The [training log](../reports/cnn_training_history.csv) records all ten epochs. [Permutation importance](../reports/feature_importance.csv) measures changes to validation ROC-AUC when each boosting feature is shuffled.

The CNN led on test ROC-AUC (.919). Persistence had the highest average precision (.346) and F1 (.393). The CNN missed 171 positive hours at its chosen threshold. Low overall calibration error can mask sparse high-probability bins. Persistence has no probability calibration.

The [weights](../models/) and [evaluation](../reports/metrics.json) are for historical research. Use only trusted artifacts when loading serialized tree models. No images are used for prediction. No online or operational performance has been established.
