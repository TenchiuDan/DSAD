import faulthandler
faulthandler.enable()

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2

# 1. Read the data
BASE = Path(__file__).resolve().parent
X_NAMES = ['education_expenditure', 'secondary_enrollment', 'tertiary_enrollment']
Y_NAMES = ['unemployment_rate', 'labor_force_participation', 'youth_unemployment']
names = X_NAMES + Y_NAMES
data = pd.read_excel(BASE / 'Education_Employment_CCA.xlsx', sheet_name='CCA_Data')
data[names] = data[names].apply(pd.to_numeric, errors='coerce')
data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=names).reset_index(drop=True)
n, p, q = len(data), len(X_NAMES), len(Y_NAMES)
if n <= p + q: raise ValueError('Too few complete observations for CCA.')
print(f'Complete observations: {n}')

# 2. Standardize
print("Starting standardization...", flush=True)

raw = data[names]
print("Extracted variables", flush=True)

if (raw.std() == 0).any():
    raise ValueError('Constant variable detected.')

print("Checked standard deviations", flush=True)

Z = (raw - raw.mean()) / raw.std(ddof=1)
print("Standardization complete", flush=True)

X = Z[X_NAMES].to_numpy()
Y = Z[Y_NAMES].to_numpy()
print("Created X and Y matrices", flush=True)

R = Z.corr()
print("Correlation matrix calculated", flush=True)

Rxx = R.to_numpy()[:p, :p]
Ryy = R.to_numpy()[p:, p:]
Rxy = R.to_numpy()[:p, p:]

print("Extracted correlation submatrices", flush=True)

# 3. Classical CCA: whiten each group, then perform SVD
# R^(-1/2) is obtained from the eigenvalues and eigenvectors.
def inverse_sqrt(R):
    values, vectors = np.linalg.eigh(R)
    if values.min() <= 1e-10: raise ValueError('Singular correlation matrix; check multicollinearity.')
    if values.max()/values.min() > 1000: print('Warning: high multicollinearity within a group.')
    return (vectors * (1 / np.sqrt(values))) @ vectors.T
print("Calculating Wx...", flush=True)
Wx = inverse_sqrt(Rxx)

print("Calculating Wy...", flush=True)
Wy = inverse_sqrt(Ryy)

print("Performing SVD...", flush=True)
L, rho, Rt = np.linalg.svd(Wx @ Rxy @ Wy, full_matrices=False)

print("SVD completed", flush=True)
rho = np.clip(rho, 0, 1)
A, B = Wx @ L, Wy @ Rt.T
U, V = X @ A, Y @ B
k = min(p,q)
# Set a consistent (but arbitrary) sign for each pair.
for j in range(k):
    if A[np.argmax(np.abs(A[:,j])),j] < 0:
        A[:,j] *= -1; B[:,j] *= -1; U[:,j] *= -1; V[:,j] *= -1
labels = [f'CV{i+1}' for i in range(k)]

# 4. Canonical weights and loadings (correlations with own scores)
weights_x = pd.DataFrame(A, index=X_NAMES, columns=labels)
weights_y = pd.DataFrame(B, index=Y_NAMES, columns=labels)
load_x = pd.DataFrame(X.T @ U / (n-1), index=X_NAMES, columns=labels)
load_y = pd.DataFrame(Y.T @ V / (n-1), index=Y_NAMES, columns=labels)

# 2. Standardize
print("Standardizing data...", flush=True)

# 5. Sequential Wilks' Lambda tests using Bartlett's chi-square approximation
rows = []
for j in range(k):
    factors = 1-rho[j:]**2
    lam = np.prod(factors)
    with np.errstate(divide='ignore'):
        statistic = -(n-1-(p+q+1)/2)*np.log(factors).sum()
    df = (p-j)*(q-j)
    rows.append([rho[j], rho[j]**2, lam, statistic, df, chi2.sf(statistic,df)])
results = pd.DataFrame(rows, index=labels, columns=['Correlation','Squared correlation','Wilks lambda','Chi-square','df','p-value'])
print('\nCanonical correlations and sequential significance tests:\n', results.round(4).to_string())
print('\nEducation weights:\n', weights_x.round(4))
print('\nEmployment weights:\n', weights_y.round(4))
print('\nEducation loadings:\n', load_x.round(4))
print('\nEmployment loadings:\n', load_y.round(4))
print('\nInterpret sequential tests from CV1 onward; stop at the first non-significant test (alpha=0.05).')

# 6. Save tables and canonical scores
scores = pd.concat([data[['country']], pd.DataFrame(U, columns=[f'U{i+1}' for i in range(k)]), pd.DataFrame(V, columns=[f'V{i+1}' for i in range(k)])], axis=1)
out = BASE / 'CCA_Results'
out.mkdir(exist_ok=True)
for name, table in [('correlations',results),('weights_education',weights_x),('weights_employment',weights_y),('loadings_education',load_x),('loadings_employment',load_y),('correlation_matrix',R),('canonical_scores',scores)]:
    table.to_csv(out / f'{name}.csv', index=name!='canonical_scores')

# 7. Visualizations
fig, ax = plt.subplots(figsize=(7,4))
ax.bar(labels,rho); ax.set_ylim(0,1); ax.set_ylabel('Canonical correlation'); ax.set_title('Canonical correlations')
for i,r in enumerate(rho): ax.text(i,min(r+.025,.97),f'{r:.3f}',ha='center')
fig.tight_layout(); fig.savefig(out/'canonical_correlations.png',dpi=150)
for j in range(k):
    fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(U[:,j], V[:,j], alpha=.7)
    ax.set(xlabel=f'U{j+1} (education)',ylabel=f'V{j+1} (employment)',title=f'Canonical pair {j+1}: r = {rho[j]:.3f}')
    fig.tight_layout(); fig.savefig(out/f'canonical_pair_{j+1}.png',dpi=150)
for name,table in [('correlation_matrix',R),('canonical_loadings',pd.concat([load_x,load_y]))]:
    fig,ax=plt.subplots(figsize=(9,6)); im=ax.imshow(table,cmap='coolwarm',vmin=-1,vmax=1)
    ax.set_xticks(range(len(table.columns)),table.columns,rotation=45,ha='right'); ax.set_yticks(range(len(table.index)),table.index)
    for i in range(len(table.index)):
        for j in range(len(table.columns)): ax.text(j,i,f'{table.iloc[i,j]:.2f}',ha='center',va='center',color='black')
    fig.colorbar(im,ax=ax); ax.set_title(name.replace('_',' ').title()); fig.tight_layout(); fig.savefig(out/f'{name}.png',dpi=150)
print(f'\nResults saved to {out}')
plt.show()
