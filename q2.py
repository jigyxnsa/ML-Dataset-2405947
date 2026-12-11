
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
years = np.array([2019, 2020, 2021, 2022, 2023]).reshape(-1, 1)
sales = np.array([10, 12, 15, 14, 19])

# Create and train the Linear Regression model
model = LinearRegression()
model.fit(years, sales)

# Predict trend values
trend = model.predict(years)

# Forecast sales for 2024
future_year = np.array([[2024]])
forecast = model.predict(future_year)

# Display results
print("Time Series Trend Analysis")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("2024 Forecast Sales:", forecast[0])

# Graph representation
plt.figure(figsize=(8, 5))

plt.plot(years, sales, marker='o', color='blue',
         label='Actual Sales')

plt.plot(years, trend, color='red',
         linestyle='--', label='Trend Line')

plt.scatter(2024, forecast[0], color='green',
            label='2024 Forecast')

plt.title("Time Series Trend Analysis")
plt.xlabel("Year")
plt.ylabel("Sales (in Crores)")
plt.xticks([2019, 2020, 2021, 2022, 2023, 2024])
plt.legend()
plt.grid(False)
plt.tight_layout()
plt.savefig("time_series.png")
plt.show()
