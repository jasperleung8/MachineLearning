import pandas as pd
from sklearn.preprocessing import LabelEncoder
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

data = pd.read_csv("dataSets/bank.csv")
print(data.info())
print(data.isnull().sum())
print(data["y"].value_counts())

for col in data.columns:
    encoder = LabelEncoder()
    data[col] = encoder.fit_transform(data[col])

print(data.info())

X = data.drop(columns=["y"])
y = data["y"]

underSampler = RandomUnderSampler(sampling_strategy="majority",random_state=42)
X,y = underSampler.fit_resample(X,y)

xtrain,xtest,ytrain,ytest = train_test_split(X,y,test_size=0.3,random_state=42)

tree = DecisionTreeClassifier()
tree.fit(xtrain,ytrain)

pred = tree.predict(xtest)
report = classification_report(ytest,pred)
matrix = confusion_matrix(ytest,pred)

print(matrix)
print(report)

