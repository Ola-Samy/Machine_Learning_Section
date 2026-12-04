"""Gaussian Naive Bayes classification example using the Iris dataset."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def main():
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )

    model = GaussianNB()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Algorithm: Gaussian Naive Bayes")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nConfusion matrix:\n", confusion_matrix(y_test, predictions))
    print("\nClassification report:\n",
          classification_report(y_test, predictions, target_names=data.target_names))

if __name__ == "__main__":
    main()
