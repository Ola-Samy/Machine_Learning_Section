"""Random Forest classification example using the Breast Cancer dataset."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def main():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )

    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Algorithm: Random Forest")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nConfusion matrix:\n", confusion_matrix(y_test, predictions))
    print("\nClassification report:\n",
          classification_report(y_test, predictions, target_names=data.target_names))

    # Show the five most important features.
    importances = sorted(
        zip(data.feature_names, model.feature_importances_),
        key=lambda item: item[1], reverse=True
    )
    print("\nTop 5 important features:")
    for name, score in importances[:5]:
        print(f"{name}: {score:.4f}")

if __name__ == "__main__":
    main()
