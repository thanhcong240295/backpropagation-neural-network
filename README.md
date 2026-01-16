# Backpropagation Neural Network (BPNN)

A simple implementation of a feedforward neural network with backpropagation algorithm using sigmoid activation function. Demonstrates solving the XOR problem, a classic non-linearly separable problem.

## Architecture

**3-Layer Network:**
- **Input Layer:** 2 neurons
- **Hidden Layer:** 4 neurons (sigmoid activation)
- **Output Layer:** 1 neuron (sigmoid activation)

```
Input (2) → Hidden (4) → Output (1)
```

## Mathematical Foundation

### Forward Propagation

**Hidden Layer:**
$$h_{input} = X \cdot W_{ih} + b_h$$
$$h_{output} = \sigma(h_{input})$$

**Output Layer:**
$$o_{input} = h_{output} \cdot W_{ho} + b_o$$
$$o_{output} = \sigma(o_{input})$$

Where $\sigma(x) = \frac{1}{1 + e^{-x}}$ is the sigmoid activation function.

### Backward Propagation

**Output Layer Gradients:**
$$\delta_o = (y - o_{output}) \cdot \sigma'(o_{output})$$
$$\Delta W_{ho} = h_{output}^T \cdot \delta_o \cdot \eta$$
$$\Delta b_o = \sum \delta_o \cdot \eta$$

**Hidden Layer Gradients:**
$$\delta_h = \delta_o \cdot W_{ho}^T \cdot \sigma'(h_{output})$$
$$\Delta W_{ih} = X^T \cdot \delta_h \cdot \eta$$
$$\Delta b_h = \sum \delta_h \cdot \eta$$

Where:
- $\sigma'(x) = x \cdot (1 - x)$ is the sigmoid derivative
- $\eta$ is the learning rate

### Loss Function

**Mean Squared Error (MSE):**
$$\text{Loss} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

## Configuration (Class Constants)

| Constant | Value | Description |
|----------|-------|-------------|
| `INPUT_SIZE` | 2 | Number of input neurons |
| `HIDDEN_SIZE` | 4 | Number of hidden neurons |
| `OUTPUT_SIZE` | 1 | Number of output neurons |
| `LEARNING_RATE` | 0.5 | Learning rate (η) |
| `EPOCHS` | 10000 | Training iterations |
| `WEIGHT_INIT_SCALE` | 0.5 | Weight initialization scale |
| `RANDOM_SEED` | 42 | Random seed for reproducibility |

## The XOR Problem

XOR (Exclusive OR) is a classic problem that cannot be solved by a single-layer perceptron because it's not linearly separable. A multi-layer network is required.

**Truth Table:**

| Input 1 | Input 2 | XOR Output |
|---------|---------|------------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

## Usage

```bash
python main.py
```

## Example Output

```
============================================================
Backpropagation Neural Network - XOR Problem
============================================================

Training Data (XOR):
Input -> Output
[0 0] -> 0
[0 1] -> 1
[1 0] -> 1
[1 1] -> 0

Training neural network...

Epoch 1000/10000, Loss: 0.203644
Epoch 2000/10000, Loss: 0.005219
Epoch 3000/10000, Loss: 0.001744
Epoch 4000/10000, Loss: 0.001005
Epoch 5000/10000, Loss: 0.000697
Epoch 6000/10000, Loss: 0.000530
Epoch 7000/10000, Loss: 0.000426
Epoch 8000/10000, Loss: 0.000355
Epoch 9000/10000, Loss: 0.000304
Epoch 10000/10000, Loss: 0.000265

============================================================
Testing trained network:
============================================================
Input: [0 0], Predicted: 0.0187, Target: 0
Input: [0 1], Predicted: 0.9845, Target: 1
Input: [1 0], Predicted: 0.9844, Target: 1
Input: [1 1], Predicted: 0.0151, Target: 0

Accuracy: 100.00%

Loss curve saved to: loss_curve.png
```

## Code Structure

### BPNN Class Methods

**Initialization:**
- `__init__()` - Initialize network configuration
- `_initialize_weights()` - Initialize weights and biases with random values

**Activation Functions:**
- `sigmoid(x)` - Sigmoid activation function
- `sigmoid_derivative(x)` - Derivative of sigmoid for backpropagation

**Core Methods:**
- `forward(X)` - Forward pass through the network
- `backward(X, y, output)` - Backward pass and weight updates
- `train(X, y, verbose=True)` - Train the network for EPOCHS iterations
- `predict(X)` - Make predictions on new data
- `calculate_loss(y, output)` - Calculate Mean Squared Error

**Visualization:**
- `plot_loss()` - Generate and save loss curve plot

## Key Features

- ✅ **Sigmoid Activation:** Smooth, differentiable activation function
- ✅ **Backpropagation:** Gradient-based weight optimization
- ✅ **MSE Loss:** Mean Squared Error for regression/binary classification
- ✅ **Class Constants:** Centralized configuration management
- ✅ **Modular Design:** Separate methods for initialization, loss calculation
- ✅ **Visualization:** Automatic loss curve generation
- ✅ **100% XOR Accuracy:** Successfully learns non-linear patterns

## Training Process

1. **Initialize** weights randomly with seed 42
2. **Forward Pass:** Compute activations through layers
3. **Calculate Loss:** MSE between predictions and targets
4. **Backward Pass:** Compute gradients for each layer
5. **Update Weights:** Apply gradients scaled by learning rate
6. **Repeat** for 10,000 epochs

## Results Analysis

**Convergence:**
- Initial loss (epoch 1000): ~0.20
- Final loss (epoch 10000): ~0.00027
- Reduction: **99.87%**

**Predictions:**
- All outputs correctly classified (>0.5 for 1, <0.5 for 0)
- Confidence margins: >0.98 for positive, <0.02 for negative

## Modifying Configuration

Edit class constants in `main.py`:

```python
class BPNN:
    INPUT_SIZE = 2          # Change input dimensions
    HIDDEN_SIZE = 4         # More neurons = more capacity
    OUTPUT_SIZE = 1         # Change output dimensions
    LEARNING_RATE = 0.5     # Higher = faster but less stable
    EPOCHS = 10000          # More = better convergence
    WEIGHT_INIT_SCALE = 0.5 # Initial weight magnitude
    RANDOM_SEED = 42        # For reproducible results
```

## Dependencies

- NumPy: Matrix operations and numerical computing
- Matplotlib: Loss curve visualization

```bash
pip install numpy matplotlib
```

## Backpropagation Algorithm Steps

1. **Forward Pass:**
   - Input → Hidden: $h = \sigma(X \cdot W_{ih} + b_h)$
   - Hidden → Output: $o = \sigma(h \cdot W_{ho} + b_o)$

2. **Calculate Error:**
   - Output error: $e_o = y - o$
   - Loss: $L = \frac{1}{n}\sum(e_o^2)$

3. **Backward Pass:**
   - Output gradient: $\delta_o = e_o \cdot \sigma'(o)$
   - Hidden gradient: $\delta_h = \delta_o \cdot W_{ho}^T \cdot \sigma'(h)$

4. **Update Weights:**
   - $W_{ho} \leftarrow W_{ho} + h^T \cdot \delta_o \cdot \eta$
   - $W_{ih} \leftarrow W_{ih} + X^T \cdot \delta_h \cdot \eta$
   - Update biases similarly

## Why XOR Requires Hidden Layers

**Linear Separability:** A single neuron can only draw one straight line to separate classes.

- **AND, OR:** Linearly separable ✅ (single line works)
- **XOR:** Not linearly separable ❌ (requires curved boundary)

**Hidden Layer Solution:** Creates non-linear decision boundaries by combining multiple linear separators.

## Extensions

**Possible Enhancements:**
- Add ReLU, Tanh activation options
- Implement momentum and Adam optimizer
- Support multi-class classification (softmax)
- Add dropout for regularization
- Implement early stopping
- Support batch/mini-batch training
- Add validation set monitoring
- Export/import trained models

## References

- [Backpropagation Algorithm](https://en.wikipedia.org/wiki/Backpropagation)
- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)
- [XOR Problem and Neural Networks](https://towardsdatascience.com/how-neural-networks-solve-the-xor-problem-59763136bdd7)

## License

Educational project for neural network demonstration.
