import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

data = pd.read_csv("insurance.csv")
data.columns = data.columns.str.strip().str.lower()

data = pd.get_dummies(data, columns=['sex', 'smoker', 'region'], drop_first=True)

data = data.dropna()

X = data.drop("expenses", axis=1)
y = data["expenses"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
print("✅ Mean Absolute Error:", round(mae, 2))

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, alpha=0.6, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Expenses")
plt.ylabel("Predicted Expenses")
plt.title("Actual vs Predicted Medical Expenses")
plt.show()