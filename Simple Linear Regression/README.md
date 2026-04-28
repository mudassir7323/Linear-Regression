# 📊 Simple Linear Regression (SLRM)

This project demonstrates **Simple Linear Regression (SLR)** using three different approaches:

1. Using **SciPy**
2. Using **Scikit-learn**
3. Implementing **from scratch (NumPy only)**

The goal is to help understand both:

* How regression works mathematically
* How it is implemented using popular Python libraries

---

## 🧠 What is Simple Linear Regression?

Simple Linear Regression fits a line:

```
ŷ = β0 + β1x
```

Where:

* **β0 (intercept)** → starting point of the line
* **β1 (slope)** → rate of change
* **ŷ** → predicted value

---

## ⚙️ Implementations

### 1️⃣ SciPy Implementation

Uses `scipy.stats.linregress`

**What it provides:**

* Slope (β1)
* Intercept (β0)
* Correlation coefficient (R)
* R² score
* P-value (statistical significance)
* Standard error

**Purpose:**
Quick statistical analysis of linear relationship.

---

### 2️⃣ Scikit-learn Implementation

Uses `LinearRegression` model.

**Steps:**

1. Split data into training and testing sets
2. Train model using `.fit()`
3. Predict using `.predict()`
4. Evaluate using:

   * Mean Squared Error (MSE)
   * R² Score

**Extras:**

* Visualization of train/test data
* Regression line plotting
* Prediction for new value (x = 11)

**Purpose:**
Practical machine learning workflow.

---

### 3️⃣ From Scratch (NumPy)

Manual implementation of regression formula.

**Steps:**

1. Compute means (x̄, ȳ)
2. Calculate slope:

   ```
   β1 = Σ(x - x̄)(y - ȳ) / Σ(x - x̄)²
   ```
3. Calculate intercept:

   ```
   β0 = ȳ - β1x̄
   ```
4. Predict values
5. Compute R² score manually
6. Plot regression line and residuals

**Purpose:**
Deep understanding of underlying mathematics.

---

## 📈 Evaluation Metrics

* **R (Correlation Coefficient)** → strength of relationship
* **R² Score** → how well model explains data
* **MSE (Mean Squared Error)** → prediction error
* **P-value** → statistical significance of slope

---

## 📊 Output

Each implementation provides:

* Regression equation
* Model accuracy (R²)
* Predictions
* Visualization plots:

  * Regression line
  * Data points
  * Residuals (errors)

Saved plots:

* `regression_sklearn.png`
* `regression_scratch.png`

---

## 🚀 Key Learning Points

* All three methods produce **similar results**
* Scikit-learn is best for real-world ML tasks
* SciPy is best for statistical insights
* Scratch implementation builds **strong fundamentals**

---

## 🛠️ Requirements

Install required libraries:

```bash
pip install numpy scipy scikit-learn matplotlib
```

---

## ▶️ How to Run

Simply run each script:

```bash
python your_script.py
```

---

## ✅ Conclusion

This project shows that:

* Linear regression is simple but powerful
* Libraries make it easy, but understanding math is crucial
* All approaches lead to the same model with different levels of abstraction

---

Muhammad Mudassir

---
