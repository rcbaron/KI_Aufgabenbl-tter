import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
y = (iris.target == 0).astype(int).reshape(-1, 1)

X = (X - X.mean(axis=0)) / X.std(axis=0)

class MLP:
    def __init__(self, input_dim, hidden_dim, output_dim, lr=0.01):
        self.lr = lr
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.01
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, output_dim) * 0.01
        self.b2 = np.zeros((1, output_dim))

    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivative(self, z):
        return (z > 0).astype(float)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def forward(self, X):
        self.X = X
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.y_hat = self.sigmoid(self.z2)
        return self.y_hat

    def loss(self, y):
        eps = 1e-15
        y_hat = np.clip(self.y_hat, eps, 1 - eps)
        return -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

    def backward(self, y):
        delta2 = self.y_hat - y
        dW2 = np.dot(self.a1.T, delta2)
        db2 = delta2
        delta1 = np.dot(delta2, self.W2.T) * self.relu_derivative(self.z1)
        dW1 = np.dot(self.X.T, delta1)
        db1 = delta1

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

epochs = 100
mlp = MLP(4, 10, 1, lr=0.01)
losses = []

for epoch in range(epochs):
    idx = np.random.permutation(len(X))
    for i in idx:
        mlp.forward(X[i:i+1])
        mlp.backward(y[i:i+1])
    mlp.forward(X)
    losses.append(mlp.loss(y))

plt.figure()
plt.plot(losses)
plt.xlabel("Epoche")
plt.ylabel("Trainingsfehler (Cross-Entropy)")
plt.title("Training des MLP auf dem Iris-Datensatz (SGD)")
plt.show()
