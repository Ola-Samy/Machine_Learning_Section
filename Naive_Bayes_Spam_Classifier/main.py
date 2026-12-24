"""
Naive Bayes Spam Email Classifier
Based on Lecture 5: Machine Learning - Naive Bayes Classifier
Run: python main.py
"""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# 1) Training data from the lecture's 8-email example.
# Each message is represented by the words "free" and/or "offer".
training_emails = [
    "free offer",  # 1: Spam
    "free",        # 2: Spam
    "free offer",  # 3: Spam
    "offer",       # 4: Spam
    "",            # 5: Ham
    "free",        # 6: Ham
    "",            # 7: Ham
    "offer",       # 8: Ham
]

training_labels = [
    "Spam", "Spam", "Spam", "Spam",
    "Ham", "Ham", "Ham", "Ham"
]

# 2) Build and train the Naive Bayes pipeline.
# CountVectorizer converts text into word counts.
# BernoulliNB(alpha=1.0) applies Laplace smoothing.
model = make_pipeline(
    CountVectorizer(binary=True, vocabulary=["free", "offer"]),
    BernoulliNB(alpha=1.0)
)

model.fit(training_emails, training_labels)


def classify_email(message):
    """Return the predicted class and class probabilities."""
    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]
    classes = model.classes_
    probability_by_class = dict(zip(classes, probabilities))
    return prediction, probability_by_class


def print_model_test():
    """Evaluate the model using the 10 test emails from the lecture."""
    test_emails = [
        "free offer",
        "free offer",
        "free offer",
        "free offer",
        "free offer",
        "",
        "",
        "",
        "",
        "",
    ]

    actual_labels = [
        "Spam", "Spam", "Spam", "Ham", "Ham",
        "Spam", "Ham", "Ham", "Ham", "Ham"
    ]

    predicted_labels = model.predict(test_emails)

    print("\n" + "=" * 55)
    print("MODEL EVALUATION")
    print("=" * 55)

    print("\n#   Actual   Predicted   Result")
    print("-" * 38)
    for index, (actual, predicted) in enumerate(
        zip(actual_labels, predicted_labels), start=1
    ):
        if actual == "Spam" and predicted == "Spam":
            result = "TP"
        elif actual == "Ham" and predicted == "Spam":
            result = "FP"
        elif actual == "Spam" and predicted == "Ham":
            result = "FN"
        else:
            result = "TN"

        print(f"{index:<3} {actual:<8} {predicted:<11} {result}")

    # Put Spam first so the confusion matrix follows the lecture's layout.
    matrix = confusion_matrix(
        actual_labels, predicted_labels, labels=["Spam", "Ham"]
    )

    print("\nConfusion Matrix (rows = Actual, columns = Predicted)")
    print("                 Predicted Spam   Predicted Ham")
    print(f"Actual Spam      {matrix[0][0]:<16} {matrix[0][1]}")
    print(f"Actual Ham       {matrix[1][0]:<16} {matrix[1][1]}")

    print("\nMetrics")
    print("-" * 38)
    print(f"Accuracy : {accuracy_score(actual_labels, predicted_labels):.2f}")
    print(
        "Precision: "
        f"{precision_score(actual_labels, predicted_labels, pos_label='Spam'):.2f}"
    )
    print(
        "Recall   : "
        f"{recall_score(actual_labels, predicted_labels, pos_label='Spam'):.2f}"
    )
    print(
        "F1-score : "
        f"{f1_score(actual_labels, predicted_labels, pos_label='Spam'):.2f}"
    )


def interactive_test():
    """Let the user enter an email and classify it."""
    print("\n" + "=" * 55)
    print("TRY YOUR OWN EMAIL")
    print("=" * 55)
    print("Type an email message, or type 'exit' to quit.")

    while True:
        message = input("\nEmail: ").strip()

        if message.lower() == "exit":
            print("Goodbye!")
            break

        if not message:
            print("Please enter a message.")
            continue

        prediction, probabilities = classify_email(message)

        print(f"\nPrediction: {prediction}")
        print("Probabilities:")
        for class_name, probability in probabilities.items():
            print(f"  {class_name}: {probability * 100:.2f}%")


if __name__ == "__main__":
    print("=" * 55)
    print("NAIVE BAYES SPAM EMAIL CLASSIFIER")
    print("=" * 55)
    print(f"Training samples: {len(training_emails)}")
    print("Algorithm: Bernoulli Naive Bayes (binary features)")
    print("Laplace smoothing alpha: 1.0")

    print_model_test()
    interactive_test()
