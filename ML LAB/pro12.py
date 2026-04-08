# Simple Linear Regression

import numpy as np
from sklearn.linear_model import LinearRegression

# Independent variable (Experience)
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)

# Dependent variable (Salary)
y = np.array([30000, 35000, 40000, 45000, 50000])

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Prediction
prediction = model.predict([[6]])

print("Coefficient", model.coef_)
print("Intercept:", model.intercept_)
print("Predicted", prediction[0])


# Multiple Linear Regression

import numpy as np
from sklearn.linear_model import LinearRegression

# Independent variables (Size, Number of Rooms)
X = np.array([
    [1000, 2],
    [1500, 3],
    [2000, 4],
    [2500, 4],
    [3000, 5]
])

# Dependent variable (House Price)
y = np.array([200000, 250000, 300000, 350000, 400000])

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict price for new house (2800 sq ft, 4 rooms)
prediction = model.predict([[2800, 4]])

print("Coefficient", model.coef_)
print("Intercept", model.intercept_)
print("Predicted ", prediction[0])