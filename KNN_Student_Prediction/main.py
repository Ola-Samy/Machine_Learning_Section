"""
K-Nearest Neighbors (KNN) - Student Pass/Fail Prediction
Based on Lecture 6: K-Nearest Neighbors.

Run:
    python main.py

This educational implementation uses the Euclidean distance formula
and majority voting, exactly as explained in the lecture.
"""

from math import sqrt
from collections import Counter

# Known students from Lecture 6, slide 16.
# Features: (study_hours, attendance)
students = [
    {"name": "P1", "study": 1, "attendance": 2, "result": "Fail"},
    {"name": "P2", "study": 2, "attendance": 1, "result": "Fail"},
    {"name": "P3", "study": 2, "attendance": 3, "result": "Fail"},
    {"name": "P4", "study": 3, "attendance": 2, "result": "Fail"},
    {"name": "P5", "study": 6, "attendance": 5, "result": "Pass"},
    {"name": "P6", "study": 7, "attendance": 7, "result": "Pass"},
    {"name": "P7", "study": 8, "attendance": 8, "result": "Pass"},
    {"name": "P8", "study": 7, "attendance": 5, "result": "Pass"},
]


def euclidean_distance(point_a, point_b):
    """Calculate straight-line distance between two 2D points."""
    study_difference = point_a[0] - point_b[0]
    attendance_difference = point_a[1] - point_b[1]

    return sqrt(
        study_difference ** 2 + attendance_difference ** 2
    )


def knn_predict(new_student, k=3, show_details=True):
    """
    Predict Pass/Fail using the K nearest known students.
    new_student is a tuple: (study_hours, attendance)
    """
    if k < 1 or k > len(students):
        raise ValueError(f"K must be between 1 and {len(students)}.")

    distances = []

    # Step 1 and 2: calculate distance from the new student
    # to every student in the known dataset.
    for student in students:
        known_point = (student["study"], student["attendance"])
        distance = euclidean_distance(new_student, known_point)

        distances.append({
            "name": student["name"],
            "distance": distance,
            "result": student["result"]
        })

    # Step 3: sort distances from smallest to largest.
    distances.sort(key=lambda item: item["distance"])

    # Select the K closest neighbors.
    nearest_neighbors = distances[:k]

    # Step 4: majority vote.
    votes = Counter(item["result"] for item in nearest_neighbors)
    prediction = votes.most_common(1)[0][0]

    if show_details:
        print("\nDistances to all known students")
        print("-" * 52)
        print(f"{'Student':<12}{'Distance':<16}{'Actual result'}")
        print("-" * 52)

        for item in distances:
            print(
                f"{item['name']:<12}"
                f"{item['distance']:<16.2f}"
                f"{item['result']}"
            )

        print(f"\nThe {k} nearest neighbors:")
        for rank, item in enumerate(nearest_neighbors, start=1):
            print(
                f"{rank}. {item['name']} | "
                f"Distance = {item['distance']:.2f} | "
                f"Result = {item['result']}"
            )

        print("\nVoting:")
        for class_name in ("Pass", "Fail"):
            print(f"{class_name}: {votes.get(class_name, 0)} vote(s)")

        print(f"\nPredicted result: {prediction}")

    return prediction, distances, nearest_neighbors


def lecture_example():
    """Reproduce the main numeric example from Lecture 6."""
    print("\n" + "=" * 58)
    print("LECTURE EXAMPLE: Q = (5, 4), K = 3")
    print("=" * 58)
    knn_predict((5, 4), k=3)


def compare_k_values():
    """Show how the prediction changes when K changes."""
    query = (5, 4)

    print("\n" + "=" * 58)
    print("COMPARING DIFFERENT K VALUES")
    print("=" * 58)
    print(f"New student: {query}\n")

    for k in (1, 3, 5, 7):
        prediction, _, neighbors = knn_predict(
            query, k=k, show_details=False
        )
        names = ", ".join(item["name"] for item in neighbors)
        print(f"K = {k}: {prediction:<5} | Neighbors: {names}")


def interactive_prediction():
    """Ask the user for a new student's features."""
    print("\n" + "=" * 58)
    print("PREDICT A NEW STUDENT")
    print("=" * 58)

    try:
        study = float(input("Enter study hours: "))
        attendance = float(input("Enter attendance value: "))
        k = int(input(f"Enter K (1 to {len(students)}): "))

        if study < 0 or attendance < 0:
            print("Values cannot be negative.")
            return

        print("\nRunning KNN...")
        knn_predict((study, attendance), k)

    except ValueError as error:
        print(f"Invalid input: {error}")


def main():
    print("=" * 58)
    print("K-NEAREST NEIGHBORS (KNN)")
    print("Student Pass/Fail Prediction")
    print("=" * 58)
    print("Features: Study hours and Attendance")
    print("Distance: Euclidean Distance")
    print("Decision: Majority Vote")

    lecture_example()
    compare_k_values()
    interactive_prediction()


if __name__ == "__main__":
    main()
