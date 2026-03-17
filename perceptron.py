import numpy as np

class Perceptron:
    def __init__(self, input_size, learning_rate=0.1):
        self.weights = np.random.randn(input_size) * 0.01
        self.bias = 0.0
        self.learning_rate = learning_rate

    def activation(self, x):
        return 1 if x >= 0 else 0

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        if np.ndim(linear_output) == 0:
            return self.activation(linear_output)
        else:
            return np.array([self.activation(x) for x in linear_output])

    def fit(self, X, y, epochs=10):
        for epoch in range(epochs):
            error_count = 0
            for xi, target in zip(X, y):
                linear_output = np.dot(xi, self.weights) + self.bias
                prediction = self.activation(linear_output)
                update = self.learning_rate * (target - prediction)
                self.weights += update * xi
                self.bias += update
                error_count += int(update != 0.0)

            print(f"Epoch {epoch + 1}, 오류: {error_count}")
            if error_count == 0:
                print("학습 완료!")
                break


# 학습 데이터
X_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_and = np.array([0, 0, 0, 1])

perceptron = Perceptron(input_size=2)
perceptron.fit(X_and, y_and)

print("\n학습된 가중치:", perceptron.weights)
print("학습된 편향:", perceptron.bias)

print("\n예측 결과:")
for x, label in zip(X_and, y_and):
    pred = perceptron.predict(x)
    print(f"입력: {x}, 라벨: {label}, 예측: {pred}")