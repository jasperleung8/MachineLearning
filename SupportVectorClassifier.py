import pandas as pd
from sklearn.datasets import load_breast_cancer

dataset = load_breast_cancer()

print(dataset.keys())

X = pd.DataFrame(dataset.data,columns=dataset.feature_names)
y = pd.Series(dataset.target)

print(X.info())