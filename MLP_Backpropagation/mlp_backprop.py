import numpy as np


class MLP:
    def __init__(self, input_dim, hidden_dim, output_dim):
        # Gewichte und Bias initialisieren
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.01
        self.b1 = np.zeros((1, hidden_dim))

        self.W2 = np.random.randn(hidden_dim, output_dim) * 0.01
        self.b2 = np.zeros((1, output_dim))

    # Aktivierungsfunktionen
    def relu(self, z):
        return np.maximum(0, z)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    # Forward Propagation
    def forward(self, X):
        # Hidden Layer
        z1 = np.dot(X, self.W1) + self.b1
        a1 = self.relu(z1)

        # Output Layer
        z2 = np.dot(a1, self.W2) + self.b2
        y_hat = self.sigmoid(z2)

        return y_hat

    # Cross-Entropy Loss
    def cross_entropy_loss(self, y, y_hat):
        eps = 1e-15  # numerische Stabilität
        y_hat = np.clip(y_hat, eps, 1 - eps)
        loss = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))
        return loss
