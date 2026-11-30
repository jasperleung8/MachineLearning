import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import classification_report, confusion_matrix

data = pd.read_csv("dataSets/adult_income.csv",sep=", ")

print(data.info())
print(data.isnull().sum())

textColumns = data.select_dtypes(include=["object"]).columns
for col in textColumns:
    encoder = LabelEncoder()
    data[col] = encoder.fit_transform(data[col])
print(data.info())

X = data.drop(columns="income")
y = data["income"]

underSampler = RandomUnderSampler(sampling_strategy="majority",random_state=42)
X,y = underSampler.fit_resample(X,y)

xtrain, xtest, ytrain, ytest = train_test_split(X,y,test_size=0.3,random_state=42)

classifier = RandomForestClassifier()
classifier.fit(xtrain,ytrain)

pred = classifier.predict(xtest)
matrix = confusion_matrix(ytest,pred)
report = classification_report(ytest,pred)

print(matrix)
print(report)
