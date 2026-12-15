import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler

data = pd.read_excel(
    "Education_Employment_CCA.xlsx",
    sheet_name="CCA_Data"
)

print(data.head())

X = data[[
    "education_expenditure",
    "secondary_enrollment",
    "tertiary_enrollment"
]]

Y = data[[
    "unemployment_rate",
    "labor_force_participation",
    "youth_unemployment"
]]


scaler_x = StandardScaler()
scaler_y = StandardScaler()

X_std = scaler_x.fit_transform(X)
Y_std = scaler_y.fit_transform(Y)


cca = CCA(n_components=3, scale=False)

cca.fit(X_std, Y_std)

U, V = cca.transform(X_std, Y_std)




correlations = []

for i in range(3):
    r = np.corrcoef(U[:, i], V[:, i])[0, 1]

    correlations.append(r)

    print(f"CV{i+1}: {r:.4f}")




weights_x = pd.DataFrame(
    cca.x_rotations_,
    index=X.columns,
    columns=["CV1", "CV2", "CV3"]
)

weights_y = pd.DataFrame(
    cca.y_rotations_,
    index=Y.columns,
    columns=["CV1", "CV2", "CV3"]
)

print("\nEducation coefficients:")
print(weights_x)

print("\nEmployment coefficients:")
print(weights_y)



loadings_x = np.corrcoef(X_std.T, U.T)[:3, 3:]

loadings_y = np.corrcoef(Y_std.T, V.T)[:3, 3:]

loadings_x = pd.DataFrame(
    loadings_x,
    index=X.columns,
    columns=["CV1", "CV2", "CV3"]
)

loadings_y = pd.DataFrame(
    loadings_y,
    index=Y.columns,
    columns=["CV1", "CV2", "CV3"]
)

print("\nEducation loadings:")
print(loadings_x)

print("\nEmployment loadings:")
print(loadings_y)




plt.bar(["CV1", "CV2", "CV3"], correlations)

plt.title("Canonical Correlations")
plt.ylabel("Correlation")
plt.ylim(0, 1)

plt.show()




plt.scatter(U[:, 0], V[:, 0])

plt.xlabel("U1 - Education")
plt.ylabel("V1 - Employment")
plt.title("First Canonical Pair")

plt.show()