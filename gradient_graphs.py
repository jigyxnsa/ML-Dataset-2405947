import numpy as np
import matplotlib.pyplot as plt
x = np.array([1, 2, 3])
y = np.array([3, 5, 7])
alpha = 0.1
w0 = 0
w1 = 0
cost_history = []
for i in range(50):
    y_pred = w0 + w1 * x
    error = y_pred - y
    cost = np.sum(error ** 2) / (2 * len(x))
    cost_history.append(cost)
    dw0 = np.sum(error) / len(x)
    dw1 = np.sum(error * x) / len(x)
    w0 = w0 - alpha * dw0
    w1 = w1 - alpha * dw1
print("Final w0:", w0)
print("Final w1:", w1)
print("Final Cost:", cost_history[-1])
plt.figure(figsize=(8, 5))
plt.plot(cost_history, marker='o')
plt.title("Cost vs Iterations")
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.grid(False)
plt.show()

# Regression Graph
plt.figure(figsize=(8, 5))
plt.scatter(x, y, label="Actual Data")
plt.plot(x, w0 + w1 * x, label="Regression Line")
plt.title("Linear Regression")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid(False)
plt.show()
