import numpy as np
import pandas as pd
import statsmodels.api as sm

# Example: X = features, y = binary labels
# X: shape (n_samples, n_features), y: shape (n_samples,)
# Replace this with your real data
X = np.random.randn(200, 3)
y = (np.random.rand(200) > 0.5).astype(int)

# Put into a DataFrame (optional but convenient)
df = pd.DataFrame(X, columns=["feat1", "feat2", "feat3"])
df["y"] = y

# Add intercept term
X_with_const = sm.add_constant(df[["feat1", "feat2", "feat3"]])

# Fit logistic regression (y ~ X)
logit_model = sm.Logit(df["y"], X_with_const)
result = logit_model.fit()

# Show summary (includes coefficients, standard errors, p-values, etc.)
print(result.summary())

# If you just want the p-values as a Series:
p_values = result.pvalues
print("\nP-values:\n", p_values)