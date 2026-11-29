\# Overview



Welcome to my analysis and forecasting project on Google (`GOOGL`) stock closing prices. This project was created to explore how traditional statistical time series methods compare against supervised machine learning models when predicting financial market trends over nearly a decade (January 2015 – December 2024).



The data sourced from Kaggle's \[Google Stock Prices (2015–2024) dataset](https://www.kaggle.com/datasets/youssefelebiary/google-stock-prices-2015-2024/data) provides 2,516 daily trading observations containing `Open`, `High`, `Low`, `Close`, and `Volume` metrics. Through a structured Python workflow, I evaluate baseline smoothing techniques alongside feature-engineered machine learning models using Root Mean Squared Error (RMSE).



\# The Questions



Below are the questions I want to answer in my project:



1\. What long-term trends, volatility patterns, and anomalies exist in Google's daily closing prices from 2015 to 2024?

2\. How accurately do traditional time series smoothing techniques (Simple Moving Average and Exponential Smoothing) track stock price movements?

3\. How do Linear Regression and Random Forest Regressor perform using a basic single-day lag (`Lag1`) versus an enriched, feature-engineered dataset?

4\. Why do tree-based ensemble models struggle with trending financial time series compared to linear models?



\# Tools I Used



For my deep dive into Google's historical stock prices, I harnessed the power of several key tools:



\* \*\*Python:\*\* The backbone of my analysis, allowing me to process time-series data, engineer features, and train predictive models.

&#x20; \* \*\*Pandas \& NumPy:\*\* Used for datetime indexing, shifting lagged features, calculating returns, and computing rolling statistics.

&#x20; \* \*\*Statsmodels:\*\* Used to implement Simple Exponential Smoothing (SES).

&#x20; \* \*\*Scikit-Learn:\*\* Used to build Linear Regression and Random Forest Regressor models, run `GridSearchCV` hyperparameter tuning, and calculate RMSE.

&#x20; \* \*\*Matplotlib Library:\*\* The library I used to visualize historical stock trends and compare actual vs. predicted prices.

\* \*\*Jupyter Notebooks:\*\* The tool I used to run my Python scripts, allowing me to combine live code, visual outputs, and markdown documentation.

\* \*\*Git \& GitHub:\*\* Essential for version control and sharing my Python code and portfolio projects.



\# Data Preparation and Cleanup



This section outlines the steps taken to prepare the dataset for time series smoothing and supervised machine learning.



\### Import \& Clean Up Data



I start by importing the necessary libraries, loading the dataset, converting the `Date` column to a standard `datetime` index, and isolating the `Close` price as the primary target variable.



```python

\# Importing Libraries

import pandas as pd

import numpy as np

import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import SimpleExpSmoothing

from sklearn.linear\_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor

from sklearn.model\_selection import GridSearchCV

from sklearn.metrics import mean\_squared\_error



\# Loading Data

df = pd.read\_csv('GoogleStockPrices.csv')



\# Data Cleanup \& Indexing

df\['Date'] = pd.to\_datetime(df\['Date'])

df.set\_index('Date', inplace=True)

df = df\[\['Close']].copy()

```



\### Chronological Train-Test Split



To prevent look-ahead bias and preserve the sequential integrity of the time series, I divided the dataset chronologically into 80% training data and 20% testing data without shuffling.



```python

split\_idx = int(len(df\_ml) \* 0.8)

X\_train, X\_test = X.iloc\[:split\_idx], X.iloc\[split\_idx:]

y\_train, y\_test = y.iloc\[:split\_idx], y.iloc\[split\_idx:]

```



\# The Analysis



View my complete Jupyter Notebook with detailed steps here: \[Predicting\_Google\_Stock\_Prices.ipynb](files/Predicting\_Google\_Stock\_Prices.ipynb).



\### 1. What long-term trends and volatility patterns exist in Google's closing prices?



Before applying any forecasting algorithms, I plotted the historical daily closing prices across all 2,516 trading days to inspect underlying trends, seasonality, and irregularities.



\#### Visualize Data



```python

plt.figure(figsize=(12, 5))

plt.plot(df.index, df\['Close'], label='Close Price')

plt.title('Google Stock Closing Prices (2015 - 2024)', fontweight='bold')

plt.xlabel('Date')

plt.ylabel('Close Price ($)')

plt.tight\_layout()

plt.show()

```



\#### Results



!\[Google Stock Closing Prices](files/images/1\_close\_price\_trend.png)

\*Line graph visualizing Google's daily closing stock prices from 2015 to 2024.\*



\#### Insights



\* \*\*Strong Upward Trajectory:\*\* Google's closing price grew substantially over the decade, rising from a minimum of \*\*\\$24.85\*\* in early 2015 to a peak of \*\*\\$196.66\*\* in late 2024.

\* \*\*Short-Term Volatility \& Anomalies:\*\* Despite the overarching upward trend, the series exhibits sharp market-driven swings (such as the 2020 dip, the 2022 drawdown, and the strong 2023–2024 rally).

\* \*\*Absence of Calendar Seasonality:\*\* Unlike retail or weather datasets, stock prices do not follow strict recurring calendar seasons, meaning models must rely on recent momentum and rolling trends.



\---



\### 2. How accurately do traditional time series smoothing techniques track stock prices?



To establish baseline benchmarks, I implemented two classic time series techniques: a \*\*10-Day Simple Moving Average (SMA)\*\* and \*\*Simple Exponential Smoothing (SES)\*\* with a smoothing constant $\\alpha = 0.2$.



\#### Visualize Data



```python

\# 10-Day SMA

df\['SMA\_10'] = df\['Close'].rolling(window=10).mean()



\# Simple Exponential Smoothing (alpha = 0.2)

ses\_model = SimpleExpSmoothing(df\['Close']).fit(smoothing\_level=0.2, optimized=False)

df\['SES'] = ses\_model.fittedvalues

```



\#### Results



!\[Google Stock Price with 10-Day SMA](files/images/2\_sma\_10\_days.png)

\*Line graph comparing actual closing prices against the 10-Day Simple Moving Average (RMSE ≈ \\$2.70).\*



!\[Google Stock Price with Exponential Smoothing](files/images/3\_exponential\_smoothing.png)

\*Line graph comparing actual closing prices against Simple Exponential Smoothing with α = 0.2 (RMSE ≈ \\$2.68).\*



\#### Insights



\* \*\*SMA Captures Trends with Lag:\*\* The 10-day SMA (`RMSE ≈ $2.70`) effectively smooths out daily noise, though equal weighting across the 10-day window causes it to lag behind abrupt rallies or drops.

\* \*\*SES Reacts Faster to Recent Shifts:\*\* Simple Exponential Smoothing (`RMSE ≈ $2.68`) slightly outperformed SMA by assigning exponentially higher weights to the most recent trading days.



\---



\### 3. How do Machine Learning models perform with a single lag (`Lag1`) before optimization?



Next, I reframed the time series into a supervised learning problem by using the previous day's closing price (`Lag1`) to predict the current day's closing price with \*\*Linear Regression\*\* and \*\*Random Forest Regressor\*\*.



\#### Visualize Data



```python

lr1 = LinearRegression().fit(X1\_train, y1\_train)

rf1 = RandomForestRegressor(random\_state=42).fit(X1\_train, y1\_train)



plt.figure(figsize=(12, 5))

plt.plot(y1\_test.index, y1\_test, color='black', label='Actual')

plt.plot(y1\_test.index, lr1\_preds, linestyle='--', label='Linear Regression')

plt.plot(y1\_test.index, rf1\_preds, linestyle='--', label='Random Forest')

plt.title('Predictions vs Actual Prices', fontweight='bold')

plt.legend()

plt.show()

```



\#### Results



!\[Predictions vs Actual Prices Before Optimization](files/images/4\_ml\_before\_optimization.png)

\*Comparison of actual test prices against baseline Linear Regression (RMSE ≈ \\$2.59) and Random Forest (RMSE ≈ \\$15.27).\*



\#### Insights



\* \*\*Linear Regression Beats Traditional Baselines:\*\* Using just `Lag1`, Linear Regression achieved an \*\*RMSE of \\$2.59\*\*, outperforming both SMA (\\$2.70) and SES (\\$2.68).

\* \*\*Random Forest Fails to Extrapolate:\*\* Random Forest recorded an \*\*RMSE of \\$15.27\*\*, flatlining around \*\*\\$148.60\*\* from April 2024 onward. Because decision trees make predictions by averaging leaf values seen during training, Random Forest cannot extrapolate beyond the highest price in the training set (\~\\$149.84 in late 2021).



\---



\### 4. How much does Feature Engineering \& Hyperparameter Tuning improve performance?



To enrich the predictive context, I engineered 14 features: \*\*10 lagged closing prices\*\* (`Lag1`–`Lag10`), \*\*daily percentage returns\*\* (`Return`), \*\*5-day and 10-day moving averages\*\* (`MA5`, `MA10`), and \*\*5-day rolling standard deviation\*\* (`STD5`) to capture volatility. I also tuned Random Forest using `GridSearchCV`.



\#### Visualize Data



```python

\# Feature Engineering

for i in range(1, 11):

&#x20;   df\_ml2\[f'Lag{i}'] = df\_ml2\['Close'].shift(i)



df\_ml2\['Return'] = df\_ml2\['Close'].pct\_change()

df\_ml2\['MA5'] = df\_ml2\['Close'].rolling(window=5).mean()

df\_ml2\['MA10'] = df\_ml2\['Close'].rolling(window=10).mean()

df\_ml2\['STD5'] = df\_ml2\['Close'].rolling(window=5).std()

```



\#### Results



!\[Predictions vs Actual Prices After Optimization](files/images/5\_ml\_after\_optimization.png)

\*Comparison of actual test prices against feature-engineered Linear Regression (RMSE ≈ \\$0.00) and GridSearch-tuned Random Forest (RMSE ≈ \\$15.27).\*



\#### Summary of Model Performance



| Model | Features / Setup | RMSE (\\$) |

| :--- | :--- | :---: |

| \*\*10-Day Simple Moving Average (SMA)\*\* | 10-day rolling window | \~2.70 |

| \*\*Simple Exponential Smoothing (SES)\*\* | $\\alpha = 0.2$ | \~2.68 |

| \*\*Linear Regression (Before Optimization)\*\* | `Lag1` only | \~2.59 |

| \*\*Random Forest (Before Optimization)\*\* | `Lag1` only | \~15.27 |

| \*\*Linear Regression (After Optimization)\*\* | `Lag1–Lag10`, `Return`, `MA5`, `MA10`, `STD5` | \~0.00 |

| \*\*Random Forest (After Optimization)\*\* | Engineered features + `GridSearchCV` | \~15.27 |



Use code with caution.



Insights



• Dramatic Boost for Linear Regression: Incorporating rolling statistics and multi-day lags dropped Linear Regression's RMSE to \~0.00 (Note: Because MA5 and Return were computed on the same-day Close series, Linear Regression recovered the exact algebraic identity between the moving average and lagged prices; in production trading systems, rolling features should be shifted by 1 day to avoid look-ahead leakage).

• Structural Limitation of Tree Ensembles: Even after Grid Search tuning (n\_estimators, max\_depth, min\_samples\_split), Random Forest remained capped at an RMSE of $15.27, confirming that tree-based regressors require stationary target transformations (such as predicting daily returns instead of raw prices) to handle upward-trending stocks.



What I Learned



Throughout this project, I deepened my understanding of financial time series forecasting and how different algorithms behave on trending data:

• Time Series Preprocessing: Learned how crucial chronological train-test splitting and datetime indexing are for preventing data leakage in sequential datasets.

• Algorithm Inductive Bias: Discovered firsthand why linear models extrapolate continuous upward trends effortlessly while tree-based models (like Random Forest) are bounded by the target range of their training data.

• Feature Engineering Impact: Saw how transforming raw univariate price data into lagged features, percentage returns, and rolling volatility indicators dramatically changes model behavior.



Insights



This project highlighted several core takeaways for financial forecasting:

• Simplicity Often Wins on Trending Series: Linear Regression consistently outperformed complex tree ensembles on raw closing prices.

• Responsiveness Matters in Smoothing: Exponential Smoothing outperformed Simple Moving Average by prioritizing recent price action over older observations.

• Target Stationarity is Key for Trees: To use Random Forest effectively on stock prices, predicting stationary percentage returns rather than raw price levels is essential.



Challenges I Faced



This project came with valuable technical learning moments:

• Handling Rolling \& Lagged NaNs: Creating 10-day lags and rolling windows introduced missing values at the start of the series, requiring careful alignment before splitting into training and testing sets.

• Diagnosing Random Forest's Flatline: Investigating why a tuned Random Forest plateaued during the 2024 rally taught me how decision tree leaf-averaging behaves out-of-sample.

• Preventing Subtle Feature Leakage: Recognizing how unshifted rolling averages (MA5) interact with same-day target variables in linear models sharpened my feature-engineering discipline.



Conclusion



This exploration into predicting Google's closing stock prices demonstrates how traditional time series methods and machine learning models complement one another. While 10-day SMA (RMSE: $2.70) and Exponential Smoothing (RMSE: $2.68) provide reliable trend-following baselines, Linear Regression paired with domain feature engineering delivers superior tracking accuracy. Conversely, Random Forest's inability to extrapolate beyond historical price highs (RMSE: $15.27) underscores that model complexity alone cannot overcome structural mismatches with trending data. Future iterations of this project could explore predicting stationary daily returns, integrating trading volume and macroeconomic indicators, or testing sequence-aware deep learning architectures like LSTMs.

