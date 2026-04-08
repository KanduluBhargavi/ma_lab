import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
boston = fetch_openml(name='boston', version=1, as_frame=True)
X = boston.data
y = boston.target

# Ensure all feature columns are numeric and handle missing values
# Convert all columns to numeric, coercing errors to NaN
X = X.apply(pd.to_numeric, errors='coerce')
y = pd.to_numeric(y, errors='coerce')

# Impute any remaining NaNs with the mean of their respective columns
# For features (X)
for col in X.columns:
    if X[col].isnull().any():
        X[col].fillna(X[col].mean(), inplace=True)
# For target (y)
if y.isnull().any():
    y.fillna(y.mean(), inplace=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)

print("Linear Regression Results")
print("--------------------------")
print("Mean Squared Error:", mse)
print("Sample Predictions:", y_pred[:5])



# POLYNOMIAL REGRESSION - Fuel Efficiency

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Sample dataset (engine size vs fuel efficiency)
engine_size = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5]).reshape(-1, 1)
mpg = np.array([35, 32, 30, 25, 22, 20])

# Convert to polynomial features
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(engine_size)

# Train model
model = LinearRegression()
model.fit(X_poly, mpg)

# Predict
engine_test = np.linspace(1, 4, 50).reshape(-1, 1)
engine_test_poly = poly.transform(engine_test)
mpg_pred = model.predict(engine_test_poly)

# Plot
plt.scatter(engine_size, mpg, label="Actual Data")
plt.plot(engine_test, mpg_pred, color='red', label="Polynomial Fit")
plt.xlabel("Engine Size")
plt.ylabel("Fuel Efficiency (MPG)")
plt.legend()
plt.title("Polynomial Regression")
plt.show()