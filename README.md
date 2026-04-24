# Coastal-Relocation-Choice-Model-Discrete-Choice-DCE-
choice experiments (they explicitly ask for this) multinomial logit relocation under risk scenarios
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

np.random.seed(42)

n=500

data=pd.DataFrame({
    'income':np.random.normal(3000,800,n),
    'flood_risk':np.random.uniform(0,1,n),
    'insurance_subsidy':np.random.randint(0,2,n),
    'emotional_attachment':np.random.uniform(1,5,n)
})

# Simulate relocation choice
utility = (
-1.8*data.flood_risk
+1.2*data.insurance_subsidy
-0.6*data.emotional_attachment
+0.0003*data.income
)

prob=1/(1+np.exp(-utility))

data['relocate']=(np.random.rand(n)<prob).astype(int)

X=data[['income','flood_risk',
'insurance_subsidy','emotional_attachment']]

y=data['relocate']

model=LogisticRegression()
model.fit(X,y)

print(dict(zip(X.columns,model.coef_[0])))
