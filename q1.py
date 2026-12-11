import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
x = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 2, 5, 4, 5])

# Create and train the Linear Regression model
model = LinearRegression()
model.fit(x, y)

# Predict values
y_pred = model.predict(x)

# Display the equation
print("Linear Regression")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print(f"Equation: y = {model.intercept_:.2f} + {model.coef_[0]:.2f}x")

# Graph representation
plt.figure(figsize=(8, 5))
plt.scatter(x, y, color="blue", label="Actual Data")
plt.plot(x, y_pred, color="red", label="Regression Line")

plt.title("Linear Regression")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.legend()
plt.grid(False)
plt.tight_layout()
plt.savefig("linear_regression.png")
plt.show()
