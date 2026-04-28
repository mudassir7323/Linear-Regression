from scipy import stats

X = [1,2,3,4,5,6,7,8,9,10]
y = [2.1, 3.9, 5.8, 8.2, 9.7, 12.1, 13.8, 16.2, 17.9, 20.1]

slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)

print(f"Slope:     {slope:.4f}")
print(f"Intercept: {intercept:.4f}")
print(f"R:         {r_value:.4f}")   # correlation coefficient
print(f"R²:        {r_value**2:.4f}")
print(f"P-value:   {p_value:.6f}")   # is β₁ statistically significant?
print(f"Std Error: {std_err:.4f}")   # uncertainty in slope