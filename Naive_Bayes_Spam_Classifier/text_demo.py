"""
Text example from Lecture 5, page 35.
Run: python text_demo.py
"""
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

emails = [
    "free offer now",
    "meeting at noon",
    "win free prize",
    "project report"
]
labels = ["spam", "ham", "spam", "ham"]

clf = make_pipeline(
    CountVectorizer(),
    MultinomialNB(alpha=1.0)
)

clf.fit(emails, labels)

new_email = "free prize offer"
print("Email:", new_email)
print("Prediction:", clf.predict([new_email])[0])

print("\nClass probabilities:")
for label, probability in zip(
    clf.classes_, clf.predict_proba([new_email])[0]
):
    print(f"{label}: {probability * 100:.2f}%")
