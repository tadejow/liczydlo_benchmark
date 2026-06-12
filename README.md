# Matrix Operations Benchmark Suite Documentation

## Overview
This software application tests and compares the performance of your Central Processing Unit (CPU) and Graphical Processing Unit (GPU) using intensive linear algebra operations. It is written using Object-Oriented Programming (OOP) concepts in Python with the PyTorch framework.

## How the Code Works

### 1. Structure
The application is split into two logical parts:
- **`utils.py` (`MatrixOpsBenchmark` class):** This class contains static methods that focus only on mathematical calculations. It does not handle timing or environment management.
- **`manager.py` (`BenchmarkManager` class):** This class acts as the supervisor (orchestrator). It sets up the test environment, generates random data matrices, runs the warm-up routines, measures execution times, and calculates performance indicators.

### 2. Execution Flow
1. The `BenchmarkManager` detects if a compatible NVIDIA GPU (CUDA) is present on your system.
2. It initializes two large square matrices ($N \times N$) filled with random values. A scaled identity matrix is added to the base matrix to guarantee that it is mathematically stable for division and determinant calculations.
3. For each device (CPU and GPU), the manager triggers a **warm-up** execution. Warm-up steps ensure that any initial hardware initialization latency or CUDA context load time does not affect the true test measurements.
4. The application records the exact start timestamp using `time.time()`.
5. The specific matrix operations are performed. If the operation runs on the GPU, `torch.cuda.synchronize()` is called to force the program to wait until the asynchronous GPU queues completely finish execution.
6. The end timestamp is captured, and the final computation time is derived.

## Explained Mathematical Metrics

### 1. Matrix Multiplication Time (Seconds)
- **What it does:** Measures the duration needed to calculate the product of two matrices ($A \times B$).
- **Why it matters:** Matrix multiplication forms the computational foundation for modern Deep Learning layers (such as Linear and Convolutional layers). Fast multiplication times indicate superior model training speed.

### 2. Matrix Inversion Time (Seconds)
- **What it does:** Calculates the time taken to find a matrix $A^{-1}$ such that $A \times A^{-1} = I$ (Identity Matrix).
- **Why it matters:** Matrix inversion requires complex data shuffling and dependent memory steps. It tests how well a processor handles heavy sequential dependencies during parallel tasks.

### 3. Matrix Determinant Time (Seconds)
- **What it does:** Computes the scalar scaling factor of the transformation matrix.
- **Why it matters:** Determinant calculations can become numerically volatile on massive matrices. This metric tests the stability and performance of underlying mathematical libraries (like LAPACK/BLAS) integrated into PyTorch.

### 4. GPU Speedup Multiplier (x Factor)
- **Formula:** $\text{Speedup} = \frac{\text{CPU Execution Time}}{\text{GPU Execution Time}}$
- **What it means:** Represents how many times faster the GPU completes a specific calculation compared to your CPU. For instance, a `50.00x` speedup means the GPU finished the task in 1/50th of the time taken by the CPU.