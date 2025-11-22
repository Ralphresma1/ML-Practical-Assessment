import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# example logistic regression output
z = 1.72

probability = sigmoid(z)
print("Probability of positive class:", probability)

# classify at threshold = 0.5
if probability >= 0.5:
    print("Predicted Class: 1")
else:
    print("Predicted Class: 0")
