# Next-Day Temperature Forecasting with RNN and LSTM

Deep Learning project by **Muhamad Fitra Kurnia (2802412332)**, Computer Science, BINUS University.

This project forecasts tomorrow's minimum temperature in Melbourne from the previous 30 days. It compares a Vanilla RNN (SimpleRNN) and an LSTM under the same settings.

- Notebook: [`RNN_LSTM_Temperature_Forecasting.ipynb`](RNN_LSTM_Temperature_Forecasting.ipynb)
- Google Colab: https://colab.research.google.com/drive/1Ts6-gWUVtQbhlDYzSQ_FmeFoNxNWamJd?usp=sharing

---

## 1. Introduction

Recurrent Neural Networks (RNNs) are designed for sequential data, where the order of observations carries meaning. An RNN reads a sequence one step at a time and keeps a hidden state that summarizes everything seen so far:

```
h_t = tanh(W_xh * x_t + W_hh * h_(t-1) + b_h)
```

A plain RNN struggles with long sequences because of the vanishing gradient problem. During Backpropagation Through Time, gradients are multiplied by the recurrent weights at every step and can shrink toward zero. Long Short-Term Memory (LSTM) adds a cell state and three gates (forget, input, output) that control what is kept, added, and exposed. This lets gradients flow across more time steps.

The goals of this project are to:

- Apply RNN and LSTM to a real forecasting problem.
- Compare both models fairly, with the same architecture size and training settings, against a simple baseline.
- Analyze when the extra complexity of LSTM is actually useful.

## 2. Case Description

**Problem:** predict the daily minimum temperature of the next day, given the last 30 days.

**Why it matters:**

- **Agriculture:** low overnight temperatures can cause frost damage, so an early forecast helps farmers protect crops.
- **Energy planning:** heating demand depends on how cold the night will be.
- **Public services and daily planning:** short-term temperature forecasts support scheduling and preparedness.

**Why RNN/LSTM fits:**

- Temperature is a time series. Tomorrow's value depends strongly on the most recent days and also follows a yearly seasonal cycle.
- The task is a **many-to-one** sequence problem. A sequence of 30 values goes in and one value comes out, which matches the recurrent architecture directly.

**Task formulation:**

- Input: 30 consecutive daily minimum temperatures, shape `(30, 1)`
- Output: the minimum temperature of day 31 (°C)
- Type: univariate time-series regression

## 3. Data Description

**Dataset:** Daily Minimum Temperatures in Melbourne, Australia (1981–1990)

- Original source: Australian Bureau of Meteorology
- Public mirror used in the notebook: https://github.com/jbrownlee/Datasets/blob/master/daily-min-temperatures.csv. A copy is included in this repository as `daily-min-temperatures.csv`.
- Size: 3,650 daily observations, from 1 January 1981 to 31 December 1990
- Columns: `Date` (YYYY-MM-DD) and `Temp` (daily minimum temperature in °C)

**Basic statistics:**

- Mean: 11.18 °C
- Standard deviation: 4.07 °C
- Minimum: 0.0 °C
- Maximum: 26.3 °C
- No missing values after parsing

![Data overview](images/01_data_overview.png)

**Observations:**

- There is a clear **yearly seasonal pattern**. Temperatures are warm in December–February and cold in June–August, because Melbourne is in the southern hemisphere.
- There is also strong **day-to-day noise** on top of the seasonal trend.

**Preprocessing:**

- **Chronological split, no shuffling.** This prevents the model from seeing the future during training.
  - Train: 1981–1988 (2,920 days)
  - Validation: 1989 (365 days), used for early stopping
  - Test: 1990 (365 days), never seen during training
- **Min-Max scaling to [0, 1].** The scaler is fitted on the training set only, to avoid data leakage.
- **Sliding windows of 30 days → next day.** Each sample is assigned to train, validation, or test based on the date of its target.
  - Train samples: 2,890
  - Validation samples: 365
  - Test samples: 365

## 4. Performance Analysis

### Models

All models are evaluated on the test year (1990), with errors converted back to °C.

- **Naive baseline:** predicts that tomorrow equals today. A useful model must beat this.
- **SimpleRNN:** SimpleRNN(64) → Dense(16, ReLU) → Dense(1)
- **LSTM:** LSTM(64) → Dense(16, ReLU) → Dense(1), with 17,953 parameters in total

**Training setup** (identical for both recurrent models):

- Loss: Mean Squared Error
- Optimizer: Adam, learning rate 0.001
- Batch size: 32
- Maximum epochs: 100, with early stopping (patience 10 on validation loss, best weights restored)
- Random seed: 42

### Results on the test year (1990)

- **Naive baseline:** MAE 2.03 °C, RMSE 2.58 °C
- **SimpleRNN:** MAE 1.76 °C, RMSE 2.28 °C, about 13% better MAE than the baseline
- **LSTM:** MAE 1.81 °C, RMSE 2.33 °C, about 11% better MAE than the baseline

Exact values can vary slightly between runs because of random weight initialization.

### Training curves

![Training curves](images/02_training_curves.png)

- Both models converge quickly. Early stopping ended training after about 20 epochs.
- Validation loss is lower than training loss. This is because the validation year (1989) is less volatile than the average training year, not because of a bug.
- There is no sign of strong overfitting. Validation loss stays flat instead of rising.

### Predictions vs actual values

![Test predictions](images/03_test_predictions.png)

- The predictions follow the **seasonal cycle** of 1990 closely: high in summer, low in winter.
- The zoomed view shows that the models track the general level well but **smooth out sudden spikes and drops**. These are caused by weather events such as cold fronts, which cannot be predicted from temperature history alone.

### Discussion

- **Both recurrent models learned useful patterns.** They beat the naive baseline by 11–13%, so they do more than copy the last value.
- **SimpleRNN and LSTM performed almost the same.** The difference is only about 0.05 °C. The input window is just 30 days, and next-day temperature mostly depends on the last few days plus the season. Without long-term dependencies, vanishing gradients are not a big problem for SimpleRNN. LSTM's gates have about 4× more recurrent parameters but bring little extra benefit here.
- **LSTM's advantage is expected with longer dependencies,** for example long text, or windows of several months where distant information matters.
- **Remaining error (about 1.8 °C MAE)** comes mostly from unpredictable short-term weather variation.

### Possible improvements

- Add more weather features: humidity, air pressure, wind, cloud cover.
- Tune the window length, the number of units, and the learning rate.
- Try stacked recurrent layers or GRU.
- Test longer windows to see where LSTM starts to outperform SimpleRNN.

## 5. Coding

### Repository structure

```
.
├── README.md                                  # this documentation
├── RNN_LSTM_Temperature_Forecasting.ipynb     # full notebook with outputs
├── daily-min-temperatures.csv                 # dataset copy
├── requirements.txt                           # Python dependencies
└── images/
    ├── 01_data_overview.png
    ├── 02_training_curves.png
    └── 03_test_predictions.png
```

### How to run

**Option A: Google Colab (recommended)**

1. Open the notebook with the Colab link at the top of this README, or upload the `.ipynb` file at https://colab.research.google.com.
2. Click **Runtime → Run all**. The dataset is downloaded automatically, and a CPU runtime is enough (about 1–2 minutes).

**Option B: Local**

```bash
pip install -r requirements.txt
jupyter notebook RNN_LSTM_Temperature_Forecasting.ipynb
```

### Key code

**Loading the data**

```python
URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"
df = pd.read_csv(URL, parse_dates=["Date"])
df["Temp"] = pd.to_numeric(df["Temp"], errors="coerce")
df = df.dropna().set_index("Date")
```

**Scaling (fitted on training data only)**

```python
series = df["Temp"].values.reshape(-1, 1)
train_end = df.index < "1989-01-01"

scaler = MinMaxScaler()
scaler.fit(series[train_end])
scaled = scaler.transform(series)
```

**Sliding windows**

```python
WINDOW = 30

def make_windows(data, window):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window:i])   # 30 previous days
        y.append(data[i])              # next day
    return np.array(X), np.array(y)

X, y = make_windows(scaled, WINDOW)
```

**Model definition (same structure for SimpleRNN and LSTM)**

```python
def build_model(cell, units=64):
    model = keras.Sequential([
        keras.Input(shape=(WINDOW, 1)),
        cell(units),                          # layers.SimpleRNN or layers.LSTM
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model

rnn_model  = build_model(layers.SimpleRNN)
lstm_model = build_model(layers.LSTM)
```

**Training with early stopping**

```python
es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
history = lstm_model.fit(X_train, y_train, validation_data=(X_val, y_val),
                         epochs=100, batch_size=32, callbacks=[es])
```

**Evaluation in °C**

```python
pred_c = scaler.inverse_transform(lstm_model.predict(X_test)).ravel()
true_c = scaler.inverse_transform(y_test).ravel()
mae  = mean_absolute_error(true_c, pred_c)
rmse = np.sqrt(mean_squared_error(true_c, pred_c))
```

**Libraries:** Python 3, TensorFlow/Keras, NumPy, pandas, scikit-learn, Matplotlib.

## References

- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10. MIT Press.
- Australian Bureau of Meteorology, daily minimum temperature data for Melbourne (1981–1990), via https://github.com/jbrownlee/Datasets.
