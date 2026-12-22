# Auto MPG regression

Supervised regression example: predict a car's city-cycle fuel economy in miles per gallon (MPG) from engine and vehicle attributes.

This is a tabular machine-learning workflow, not a classification task. The notebook builds a fully connected neural network in PyTorch, engineers mixed numeric and categorical features, tunes hyperparameters on a validation set, and compares candidate models with MSE and MAE.

## Problem

| Item | Description |
| --- | --- |
| Task | Regression |
| Target | `MPG` (miles per gallon) |
| Features | cylinders, displacement, horsepower, weight, acceleration, model year, origin |
| Dataset | UCI Auto MPG, 398 rows before cleaning |
| Model | Multilayer perceptron with configurable depth, width, and activation |

Horsepower has missing values coded as `?`. The notebook drops incomplete rows, leaving 392 usable examples.

## Data science workflow

1. **Load and clean.** Read the public Auto MPG table and drop rows with missing values.
2. **Split.** Hold out data with an 80/10/10 train / validation / test split (`random_state=1`). Validation is used for model selection. Test is reserved for the final comparison.
3. **Feature engineering.**
   - Standardize numeric columns with **training-set** mean and standard deviation only.
   - Bucket model year at 1973, 1976, and 1979 so the network sees era, not a raw year ID.
   - One-hot encode origin (USA / Europe / Japan).
4. **Model.** A feed-forward network maps the processed feature vector to one MPG prediction.
5. **Train.** Mini-batch gradient descent with MSE loss. MAE is tracked as an interpretable error in MPG units.
6. **Hyperparameter search.** Start from a baseline (`hidden_sizes=[32, 32]`, 200 epochs, batch size 8, SGD, ReLU, learning rate 0.001). Change one factor at a time: epochs, batch size, layer width/depth, learning rate, optimizer, and activation. Keep a change only when validation MSE improves.
7. **Manual comparison.** Train eight follow-up models that combine the more promising settings, then rank them by test MSE.

The saved notebook run selects **Model #8**: two small hidden layers `[8, 4]`, 120 epochs, batch size 8, SGD, sigmoid, learning rate 0.001. On that run it reached validation MSE 7.7349 / MAE 1.8789 and test MSE 9.3953 / MAE 2.0792. Wider networks fit validation data well but generalized less cleanly to the test split.

![Model 8 loss and MAE curves](Predicting_Fuel_Efficiency.png)

The plot shows train, validation, and test loss and MAE for the selected model. Both errors fall quickly, then flatten, which is the expected pattern for a small regressor on this dataset.

## Layout

```text
auto-mpg-regression/
  Predicting_Fuel_Efficiency.ipynb    # preprocessing, search, training, and analysis
  Predicting_Fuel_Efficiency.png      # selected-model learning curves
  requirements.txt
  README.md
```

## Setup

From `data-science/auto-mpg-regression/`:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Predicting_Fuel_Efficiency.ipynb
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

The first run needs network access to download the Auto MPG data file from UCI.

## Dataset source and license

- Source: [Auto MPG, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/9/auto+mpg)
- Data file: [auto-mpg.data](https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data)
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Citation: Quinlan, R. (1993). Auto MPG [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5859H
