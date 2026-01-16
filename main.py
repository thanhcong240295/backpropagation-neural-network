import numpy as np
import matplotlib.pyplot as plt


class BPNN:
    INPUT_SIZE = 2
    HIDDEN_SIZE = 4
    OUTPUT_SIZE = 1
    LEARNING_RATE = 0.5
    EPOCHS = 10000
    WEIGHT_INIT_SCALE = 0.5
    RANDOM_SEED = 42

    def __init__(self):
        self.input_size = self.INPUT_SIZE
        self.hidden_size = self.HIDDEN_SIZE
        self.output_size = self.OUTPUT_SIZE
        self.learning_rate = self.LEARNING_RATE
        
        self.loss_history = []
        self._initialize_weights()
    
    def _initialize_weights(self):
        np.random.seed(self.RANDOM_SEED)
        self.weights_input_hidden = np.random.randn(self.input_size, self.hidden_size) * self.WEIGHT_INIT_SCALE
        self.bias_hidden = np.zeros((1, self.hidden_size))
        
        self.weights_hidden_output = np.random.randn(self.hidden_size, self.output_size) * self.WEIGHT_INIT_SCALE
        self.bias_output = np.zeros((1, self.output_size))
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def calculate_loss(self, y, output):
        return np.mean(np.square(y - output))
    
    def forward(self, X):
        self.hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        self.hidden_output = self.sigmoid(self.hidden_input)
        
        self.final_input = np.dot(self.hidden_output, self.weights_hidden_output) + self.bias_output
        self.final_output = self.sigmoid(self.final_input)
        
        return self.final_output
    
    def backward(self, X, y, output):
        self.output_error = y - output
        self.output_delta = self.output_error * self.sigmoid_derivative(output)
        
        self.hidden_error = self.output_delta.dot(self.weights_hidden_output.T)
        self.hidden_delta = self.hidden_error * self.sigmoid_derivative(self.hidden_output)
        
        self.weights_hidden_output += self.hidden_output.T.dot(self.output_delta) * self.learning_rate
        self.bias_output += np.sum(self.output_delta, axis=0, keepdims=True) * self.learning_rate
        
        self.weights_input_hidden += X.T.dot(self.hidden_delta) * self.learning_rate
        self.bias_hidden += np.sum(self.hidden_delta, axis=0, keepdims=True) * self.learning_rate
    
    def train(self, X, y, verbose=True):
        for epoch in range(self.EPOCHS):
            output = self.forward(X)
            self.backward(X, y, output)
            
            loss = self.calculate_loss(y, output)
            self.loss_history.append(loss)
            
            if verbose and (epoch + 1) % 1000 == 0:
                print(f"Epoch {epoch + 1}/{self.EPOCHS}, Loss: {loss:.6f}")
    
    def predict(self, X):
        return self.forward(X)
    
    def plot_loss(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.loss_history, 'b-', linewidth=2)
        plt.title('Training Loss Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Mean Squared Error')
        plt.grid(True, alpha=0.3)
        plt.savefig('loss_curve.png', dpi=150, bbox_inches='tight')
        print("Loss curve saved to: loss_curve.png")


def xor_example():
    print("=" * 60)
    print("Backpropagation Neural Network - XOR Problem")
    print("=" * 60)
    print()
    
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])
    
    y = np.array([[0],
                  [1],
                  [1],
                  [0]])
    
    print("Training Data (XOR):")
    print("Input -> Output")
    for i in range(len(X)):
        print(f"{X[i]} -> {y[i][0]}")
    print()
    
    nn = BPNN()
    
    print("Training neural network...")
    print()
    nn.train(X, y, verbose=True)
    print()
    
    print("=" * 60)
    print("Testing trained network:")
    print("=" * 60)
    predictions = nn.predict(X)
    
    for i in range(len(X)):
        print(f"Input: {X[i]}, Predicted: {predictions[i][0]:.4f}, Target: {y[i][0]}")
    print()
    
    accuracy = np.mean((predictions > 0.5) == y) * 100
    print(f"Accuracy: {accuracy:.2f}%")
    print()
    
    nn.plot_loss()


def main():
    xor_example()


if __name__ == "__main__":
    main()
