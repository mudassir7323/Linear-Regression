import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ── Data ────────────────────────────────────────────────────────
X = np.array([1,2,3,4,5,6,7,8,9,10], dtype=float).reshape(-1, 1)  # must be 2D
y = np.array([2.1, 3.9, 5.8, 8.2, 9.7, 12.1, 13.8, 16.2, 17.9, 20.1])

# ── Train/Test split ────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Fit the model ───────────────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)

print(f"β₁ (slope)     = {model.coef_[0]:.4f}")
print(f"β₀ (intercept) = {model.intercept_:.4f}")

# ── Evaluate on test set ────────────────────────────────────────
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

print(f"\nMSE on test = {mse:.4f}")
print(f"R²  on test = {r2:.4f}")

# ── Predict new value ───────────────────────────────────────────
x_new = np.array([[11]])
print(f"\nPrediction for x=11: ŷ = {model.predict(x_new)[0]:.4f}")

# ── Plot ────────────────────────────────────────────────────────
X_line = np.linspace(0, 12, 100).reshape(-1, 1)
y_line = model.predict(X_line)

plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, color='steelblue', label='Train', zorder=5)
plt.scatter(X_test,  y_test,  color='green',     label='Test',  zorder=5, marker='^', s=80)
plt.plot(X_line, y_line, color='darkorange', linewidth=2,
         label=f"ŷ = {model.intercept_:.2f} + {model.coef_[0]:.2f}x")
plt.xlabel('x'), plt.ylabel('y')
plt.title(f'Linear Regression via sklearn (R² = {r2:.4f})')
plt.legend()
plt.tight_layout()
plt.savefig('regression_sklearn.png', dpi=150)
plt.show()