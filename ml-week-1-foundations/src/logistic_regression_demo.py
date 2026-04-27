from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

X, y = make_classification(n_samples=100)

model = LogisticRegression()
model.fit(X, y)

y_pred = model.predict(X)

print(classification_report(y, y_pred))
