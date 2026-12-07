from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.svm import SVC
import pandas as pd


dataset = load_breast_cancer()
X = pd.DataFrame(dataset.data,columns=dataset.feature_names)
y = pd.Series(dataset.target)

print(X.info())
print(X.shape)


scaler = MinMaxScaler()
X = scaler.fit_transform(X)
print(X.shape)
print(X[0])
n = 5

pca = PCA(n)
X = pca.fit_transform(X)

print(X.shape)
print(X[0])

data = pd.DataFrame(X,columns=["PC"+str(i) for i in range(1,n+1)])
print(data)

xtrain,xtest,ytrain,ytest = train_test_split(X,y,test_size=0.3,random_state=42)
svc = SVC(kernel="linear")
svc.fit(xtrain,ytrain)

pred = svc.predict(xtest)
matrix = confusion_matrix(ytest,pred)
report = classification_report(ytest,pred)

print(matrix)
print(report)
