
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
data = {
    'Y': [35, 10, 9, 30, 20, 23, 28, 8, 29, 4, 18, 14, 32, 6, 8, 37, 25, 15, 30, 10],
    'X1': [8.4, 2, 3.5, 10.4, 8.5, 0.2, 12.4, 7, 5.8, 3, 6, 5.5, 9, 1.1, 2.1, 10, 7, 5, 8.3, 4.4],
    'X2': [8, 6.5, 6.2, 5, 6.5, 7.3, 6.4, 6, 6.1, 5.4, 7.3, 6.6, 6.5, 5.8, 7.1, 8.5, 5.5, 5, 7.9, 4.5],
    'X3': [1, 8.5, 6.5, 1.5, 7.5, 4.5, 4, 10, 3, 11, 4.5, 5.5, 2.5, 7, 9, 2, 3, 4.5, 3, 7.9]
}
df = pd.DataFrame(data)
X = df[['X1', 'X2', 'X3']]
y = df['Y']
model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)
print("R2 Score:", r2_score(y, y_pred))
print("Mean Squared Error:", mean_squared_error(y, y_pred))

print("\nActual vs Predicted:")
print(pd.DataFrame({
    'Actual Y': y,
    'Predicted Y': y_pred
}))
plt.figure(figsize=(8, 5))
plt.scatter(y, y_pred, label='Predicted Values')
low = min(y.min(), y_pred.min())
high = max(y.max(), y_pred.max())

plt.plot([low, high], [low, high], 'r--',
         label='Perfect Prediction')

plt.xlabel('Actual Y')
plt.ylabel('Predicted Y')
plt.title('Actual vs Predicted Values')
plt.legend()
plt.tight_layout()
plt.show()

residuals = y - y_pred

plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='red', linestyle='--')

plt.xlabel('Predicted Y')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.tight_layout()
plt.show()
