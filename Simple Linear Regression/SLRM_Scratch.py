import numpy as np
import matplotlib.pyplot as plt

# ── Sample data ────────────────────────────────────────────────
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
y = np.array([2.1, 3.9, 5.8, 8.2, 9.7, 12.1, 13.8, 16.2, 17.9, 20.1], dtype=float)

# ── Step 1: Compute means ───────────────────────────────────────
x_mean = np.mean(X)   # x̄
y_mean = np.mean(y)   # ȳ

# ── Step 2: Compute slope β₁ ───────────────────────────────────
#   β₁ = Σ(xᵢ - x̄)(yᵢ - ȳ) / Σ(xᵢ - x̄)²
numerator   = np.sum((X - x_mean) * (y - y_mean))
denominator = np.sum((X - x_mean) ** 2)
beta_1 = numerator / denominator

# ── Step 3: Compute intercept β₀ ───────────────────────────────
#   β₀ = ȳ - β₁·x̄
beta_0 = y_mean - beta_1 * x_mean

print(f"Slope     β₁ = {beta_1:.4f}")
print(f"Intercept β₀ = {beta_0:.4f}")
print(f"Equation: ŷ = {beta_0:.4f} + {beta_1:.4f}·x")

# ── Step 4: Make predictions ────────────────────────────────────
y_pred = beta_0 + beta_1 * X

# ── Step 5: Evaluate — R² Score ────────────────────────────────
SSE = np.sum((y - y_pred) ** 2)          # residual sum of squares
SST = np.sum((y - y_mean) ** 2)          # total sum of squares
R2  = 1 - (SSE / SST)

print(f"\nSSE  = {SSE:.4f}")
print(f"SST  = {SST:.4f}")
print(f"R²   = {R2:.4f}")

# ── Step 6: Predict a new value ─────────────────────────────────
x_new = 11
y_new = beta_0 + beta_1 * x_new
print(f"\nPrediction for x=11: ŷ = {y_new:.4f}")

# ── Step 7: Plot ────────────────────────────────────────────────
plt.figure(figsize=(8, 5))
plt.scatter(X, y, color='steelblue', zorder=5, label='Actual data')
plt.plot(X, y_pred, color='darkorange', linewidth=2, label=f'ŷ = {beta_0:.2f} + {beta_1:.2f}x')

# Draw residuals
for xi, yi, ypi in zip(X, y, y_pred):
    plt.plot([xi, xi], [yi, ypi], color='red', linewidth=0.8, linestyle='--', alpha=0.6)

plt.xlabel('x'), plt.ylabel('y')
plt.title(f'Simple Linear Regression (R² = {R2:.4f})')
plt.legend()
plt.tight_layout()
plt.savefig('regression_scratch.png', dpi=150)
plt.show()