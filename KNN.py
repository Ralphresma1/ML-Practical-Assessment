import math
from collections import Counter

def euclidean_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def normalize_data(data):
    # data is a list of (features, label)
    if not data:
        return data, [], []

    num_features = len(data[0][0])
    mins = [float('inf')] * num_features
    maxs = [float('-inf')] * num_features

    # find min and max values
    for features, _ in data:
        for i, value in enumerate(features):
            mins[i] = min(mins[i], value)
            maxs[i] = max(maxs[i], value)

    def normalize_point(point):
        normalized = []
        for i, val in enumerate(point):
            if maxs[i] == mins[i]:
                normalized.append(0.0)
            else:
                normalized.append((val - mins[i]) / (maxs[i] - mins[i]))
        return normalized

    normalized_data = [(normalize_point(f), label) for f, label in data]
    return normalized_data, mins, maxs

def normalize_single(point, mins, maxs):
    normalized = []
    for i, val in enumerate(point):
        if maxs[i] == mins[i]:
            normalized.append(0.0)
        else:
            normalized.append((val - mins[i]) / (maxs[i] - mins[i]))
    return normalized

def predict_knn(new_point, data, k):
    normalized_data, mins, maxs = normalize_data(data)
    new_point_norm = normalize_single(new_point, mins, maxs)

    distances = []
    for features, label in normalized_data:
        dist = euclidean_distance(new_point_norm, features)
        distances.append((dist, label))

    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:k]

    votes = [label for _, label in k_nearest]
    prediction = Counter(votes).most_common(1)[0][0]
    return prediction

# Example:
if __name__ == "__main__":
    dataset = [
        ([160, 55], "A"),
        ([170, 65], "A"),
        ([155, 50], "A"),
        ([180, 80], "B"),
        ([175, 75], "B"),
        ([185, 90], "B"),
    ]

    new_sample = [172, 68]
    print("Predicted class:", predict_knn(new_sample, dataset, k=3))
