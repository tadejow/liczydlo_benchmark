import torch
import time
from utils import MatrixOpsBenchmark


class BenchmarkManager:
    """
    Orchestrates and manages the execution of matrix operation benchmarks
    across available hardware devices (CPU and GPU).
    """

    def __init__(self, matrix_size: int = 2000) -> None:
        self.matrix_size = matrix_size
        self.results = {}

    def run_benchmark(self) -> None:
        """Runs the complete suite of matrix operations across available devices."""
        print(f"Initializing Benchmark Suite | Matrix Size: {self.matrix_size} x {self.matrix_size}")

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        else:
            print("Notice: CUDA GPU is not available. Running CPU benchmarks only.")

        for device_name in devices:
            device = torch.device(device_name)
            print(f"\n--- Executing Operations on Device: {device_name.upper()} ---")
            self.results[device_name] = {}

            # Create stable matrices (add identity to ensure invertibility)
            a = torch.randn(self.matrix_size, self.matrix_size, device=device) + torch.eye(self.matrix_size,
                                                                                           device=device) * self.matrix_size
            b = torch.randn(self.matrix_size, self.matrix_size, device=device)

            # 1. Matrix Multiplication Benchmark
            _ = MatrixOpsBenchmark.run_multiplication(a, b)  # Warm-up
            if device.type == "cuda": torch.cuda.synchronize()
            start = time.time()
            _ = MatrixOpsBenchmark.run_multiplication(a, b)
            if device.type == "cuda": torch.cuda.synchronize()
            self.results[device_name]["Multiplication"] = time.time() - start

            # 2. Matrix Inversion Benchmark
            _ = MatrixOpsBenchmark.run_inversion(a)  # Warm-up
            if device.type == "cuda": torch.cuda.synchronize()
            start = time.time()
            _ = MatrixOpsBenchmark.run_inversion(a)
            if device.type == "cuda": torch.cuda.synchronize()
            self.results[device_name]["Inversion"] = time.time() - start

            # 3. Matrix Determinant Benchmark
            _ = MatrixOpsBenchmark.run_determinant(a)  # Warm-up
            if device.type == "cuda": torch.cuda.synchronize()
            start = time.time()
            _ = MatrixOpsBenchmark.run_determinant(a)
            if device.type == "cuda": torch.cuda.synchronize()
            self.results[device_name]["Determinant"] = time.time() - start

        self._display_results()

    def _display_results(self) -> None:
        """Prints collected metrics and speedup factor comparison."""
        print("\n" + "=" * 50)
        print("                BENCHMARK RESULTS")
        print("=" * 50)
        for device, metrics in self.results.items():
            print(f"\nDevice: {device.upper()}")
            for op, duration in metrics.items():
                print(f"  - {op}: {duration:.4f} seconds")

        if "cuda" in self.results and "cpu" in self.results:
            print("\n" + "=" * 50)
            print("            GPU SPEEDUP MULTIPLIER")
            print("=" * 50)
            for op in self.results["cpu"]:
                cpu_time = self.results["cpu"][op]
                gpu_time = self.results["cuda"][op]
                speedup = cpu_time / gpu_time if gpu_time > 0 else 0
                print(f"  - {op}: {speedup:.2f}x faster on GPU")
            print("=" * 50 + "\n")


if __name__ == "__main__":
    manager = BenchmarkManager(matrix_size=2500)
    manager.run_benchmark()