import numpy as np

class MLP:
    def __init__(self, input_dim, hidden_dim, output_dim, lr=0.01):
        self.lr = lr

        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.01
        self.b1 = np.zeros((1, hidden_dim))

        self.W2 = np.random.randn(hidden_dim, output_dim) * 0.01
        self.b2 = np.zeros((1, output_dim))

    # Aktivierungsfunktionen
    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivative(self, z):
        return (z > 0).astype(float)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    # Forward Propagation
    def forward(self, X):
        self.X = X

        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.relu(self.z1)

        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.y_hat = self.sigmoid(self.z2)

        return self.y_hat

    # Cross-Entropy Loss
    def loss(self, y):
        eps = 1e-15
        y_hat = np.clip(self.y_hat, eps, 1 - eps)
        return -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

    # Backpropagation
    def backward(self, y):
        m = y.shape[0]

        # Fehler Ausgangsschicht (Sigmoid + Cross-Entropy)
        delta2 = self.y_hat - y  # (m, output_dim)

        # Gradienten Output Layer
        dW2 = np.dot(self.a1.T, delta2) / m
        db2 = np.sum(delta2, axis=0, keepdims=True) / m

        # Fehler versteckte Schicht (Fehlerpropagation!)
        delta1 = np.dot(delta2, self.W2.T) * self.relu_derivative(self.z1)

        # Gradienten
