import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


dataset = load_breast_cancer()

print(dataset.keys())

X = pd.DataFrame(dataset.data,columns=dataset.feature_names)
y = pd.Series(dataset.target)

print(X.info())

xtrain,xtest,ytrain,ytest = train_test_split(X,y,test_size=0.3,random_state=42)

classifier = SVC(kernel="linear")
classifier.fit(xtrain,ytrain)

pred = classifier.predict(xtest)
report = classification_report(ytest,pred)
matrix = confusion_matrix(ytest,pred)

print(matrix)
print(report)