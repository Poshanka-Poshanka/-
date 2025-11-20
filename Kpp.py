import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error

# 1. Генерація випадкових даних
np.random.seed(42)
X = np.random.rand(1000, 1) * 100  # 1000 значень у діапазоні [0, 100]
y = np.sin(X).ravel() + np.random.normal(0, 0.1, X.shape[0])  # синус + шум

# 2. Нормалізація значень
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 3. Розділення на тренувальну та тестову вибірки
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 4. Навчання KNN-регресора з різними значеннями K
k_values = range(1, 21)
mse_values = []

for k in k_values:
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mse_values.append(mse)

# 5. Вибір оптимального K
best_k = k_values[np.argmin(mse_values)]
print(f"Найкращий K: {best_k}, MSE на тестовій вибірці: {min(mse_values):.4f}")

# 6. Навчання остаточної моделі з найкращим K
knn_best = KNeighborsRegressor(n_neighbors=best_k)
knn_best.fit(X_train, y_train)
y_pred_best = knn_best.predict(X_test)

# 7. Візуалізація
plt.figure(figsize=(14, 5))

# a) Графік MSE для різних K
plt.subplot(1, 2, 1)
plt.plot(k_values, mse_values, marker='o')
plt.title('MSE для різних значень K')
plt.xlabel('K')
plt.ylabel('MSE')
plt.grid(True)

# b) Графік прогнозу на тестовій вибірці
plt.subplot(1, 2, 2)
plt.scatter(X_test, y_test, color='blue', label='Тестові дані')
plt.scatter(X_test, y_pred_best, color='red', label='Прогноз KNN')
plt.title(f'KNN-регресія (K={best_k})')
plt.xlabel('X (нормалізоване)')
plt.ylabel('y')
plt.legend()
plt.grid(True)

plt.show()
