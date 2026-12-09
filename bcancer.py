from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load data: 569 samples, 30 features, binary target (malignant=0, benign=1)
X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))
