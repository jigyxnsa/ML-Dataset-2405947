
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
years = np.array([2019, 2020, 2021, 2022, 2023]).reshape(-1, 1)
sales = np.array([10, 12, 15, 14, 19])
model = LinearRegression()
model.fit(years, sales)
trend = model.predict(years)
future_year = np.array([[2024]])
forecast = model.predict(future_year)
print("Time Series Trend Analysis")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("2024 Forecast Sales:", forecast[0])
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
