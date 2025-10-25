# Rust Neural Network Implementation

## Overview

This project implements a minimal feed-forward neural network (single hidden layer) in **Rust** using the [`ndarray`](https://docs.rs/ndarray/latest/ndarray/) and [`rand`](https://docs.rs/rand/latest/rand/) crates. It is designed as an educational project to explore:

- Neural network fundamentals (forward pass, backward pass, gradient descent)
- Rust syntax, ownership, and memory safety
- Optimized operations using `ndarray` for matrices and vectors
- Implementing neural networks without high-level frameworks like PyTorch or TensorFlow

---

## Motivation

Most neural network tutorials use Python with frameworks like NumPy, PyTorch, or TensorFlow. This project explores:

- How to implement a neural network **from scratch in Rust**
- How Rust’s **memory safety and zero-cost abstractions** can lead to efficient implementations
- How traits, structs, and in-place operations (`mapv_inplace`, `-=`) optimize memory usage

---

## Features

- **Single hidden layer neural network**
- Forward pass with **ReLU** activation
- Output layer with **Softmax** activation for multi-class classification
- Backward pass calculating gradients for all weights and biases
- Gradient descent update step with in-place operations
- Single-sample prediction
- Numerically stable softmax implementation
- Utility functions for one-hot encoding, accuracy, train/test split, and ASCII image display

---

## Dependencies

- [`ndarray`](https://docs.rs/ndarray/latest/ndarray/) → Provides `Array1` (vector) and `Array2` (matrix) structures
- [`rand`](https://docs.rs/rand/latest/rand/) → Random number generation for weight initialization

Add these to your `Cargo.toml`:

```toml
[dependencies]
ndarray = "0.15"
rand = "0.8"
```

---

## Project Structure

```
rust_nn/
├── Cargo.toml
└── src/
    ├── main.rs
    ├── nn_model.rs
    └── utils.rs
```

### `main.rs` Outline

- Loads MNIST data from CSV
- Splits into train/test sets
- One-hot encodes labels
- Trains the neural network using SGD
- Evaluates accuracy on test set

### `nn_model.rs` Outline

- Defines `NeuralNetwork` struct with weights and biases
- Implements:
  - `new` (constructor, random init)
  - `forward` (ReLU + Softmax)
  - `backward` (gradient calculation)
  - `update` (gradient descent)
  - `predict_single` (argmax prediction)

### `utils.rs` Outline

- `one_hot_encode(label, num_classes)`
- `train_test_split(images, labels, test_ratio)`
- `accuracy(preds, labels)`
- `display_image(x)` (ASCII art for MNIST)

---

## Implementation Details

### Neural Network Structure

- **Input layer:** 784 (MNIST pixels)
- **Hidden layer:** Configurable (default 64)
- **Output layer:** 10 (digits 0-9)

### Forward Pass

- $z_1 = x \cdot W_1 + b_1$
- $a_1 = \text{ReLU}(z_1)$
- $z_2 = a_1 \cdot W_2 + b_2$
- $a_2 = \text{softmax}(z_2)$

### Backward Pass

- Computes gradients for all weights and biases using chain rule
- Uses outer products and element-wise operations
- Updates parameters with gradient descent

### Utility Functions

- **One-hot encoding:** Converts integer labels to one-hot vectors
- **Train/test split:** Randomly splits data
- **Accuracy:** Computes classification accuracy
- **Display image:** Prints MNIST digit as ASCII art

---

## Example Usage

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (images, labels) = load_mnist_data("data/mnist_train.csv")?;
    let (x_train, x_test, y_train, y_test) = train_test_split(&images, &labels, 0.2);

    let y_train_oh = one_hot_encode(&y_train, 10);
    let y_test_oh = one_hot_encode(&y_test, 10);

    let mut nn = NeuralNetwork::new(784, 64, 10);
    let epochs = 10;
    let learning_rate = 0.01;

    for epoch in 0..epochs {
        for (x, y) in x_train.outer_iter().zip(y_train_oh.outer_iter()) {
            let (z1, a1, _z2, a2) = nn.forward(&x);
            let (dw1, db1, dw2, db2) = nn.backward(&x, &y, &z1, &a1, &a2);
            nn.update(&dw1, &db1, &dw2, &db2, learning_rate);
        }
        println!("Epoch {}/{} completed", epoch + 1, epochs);
    }

    let mut correct = 0;
    for (x, &y) in x_test.outer_iter().zip(y_test.iter()) {
        let (predicted_class, _) = nn.predict_single(&x);
        if predicted_class as u8 == y {
            correct += 1;
        }
    }
    let accuracy = correct as f32 / y_test.len() as f32;
    println!("Test Accuracy: {:.2}%", accuracy * 100.0);
    Ok(())
}
```

---

## Pros of this Implementation

- **Educational:** Teaches neural network internals in Rust
- **Memory-efficient:** Uses in-place operations and `.view()` to avoid allocations
- **Numerically stable:** Softmax subtraction of max prevents overflow
- **Rust idiomatic:** Uses traits, ownership, and borrowing correctly

---

## Limitations / Cons

- Only supports **single sample at a time** (no batch processing)
- Only supports **single hidden layer**
- No advanced features like dropout, momentum, or adaptive optimizers
- Not as fast as frameworks using GPU acceleration (PyTorch/TensorFlow)

---

## Next Steps / Extensions

- Implement **batch processing** (`Array2<f32>` for multiple inputs)
- Implement **multi-layer networks** (more hidden layers)
- Add **loss functions** (cross-entropy, MSE)
- Add **training loop** with epochs and learning rate scheduling
- Use **ndarray-linalg** for BLAS acceleration

---

## Learning Points

- How to use `ndarray` for matrix math in Rust
- How to implement neural network math (dot, mapv, insert_axis, etc.)
- How to structure Rust code for numerical computing
- How to write numerically proper code which is stable(softmax,etc)

---

## References

- [Rust Book](https://doc.rust-lang.org/book/)
- [ndarray Documentation](https://docs.rs/ndarray/latest/ndarray/)
- [rand Documentation](https://docs.rs/rand/latest/rand/)
- [Softmax and ReLU](https://en.wikipedia.org/wiki/Softmax_function)

---

## Conclusion

This project demonstrates how to implement a neural network from scratch in Rust, balancing educational clarity and performance. It shows how Rust’s memory safety, zero-cost abstractions, and ndarray operations can be used to build efficient numerical algorithms.

---

## Network Flow Diagram

```mermaid
flowchart TD
    X((Input Layer: x)) --> Z1[Linear Transformation: Z1 = W1·x + b1]
    Z1 --> A1>Activation: ReLU(Z1)]
    A1 --> Z2[Linear Transformation: Z2 = W2·A1 + b2]
    Z2 --> A2((Output Layer: Softmax(Z2)))



```

---

