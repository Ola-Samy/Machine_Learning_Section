"""Linear Regression example using scikit-learn's Diabetes dataset."""
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def main():
    data = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Algorithm: Linear Regression")
    print(f"MAE:  {mean_absolute_error(y_test, predictions):.3f}")
    print(f"MSE:  {mean_squared_error(y_test, predictions):.3f}")
    print(f"RMSE: {mean_squared_error(y_test, predictions) ** 0.5:.3f}")
    print(f"R²:   {r2_score(y_test, predictions):.3f}")

if __name__ == "__main__":
    main()
