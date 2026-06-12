import torch


class MatrixOpsBenchmark:
    """
    A class containing various matrix operations used for benchmarking CPU and GPU performance.
    Adheres to standard ISO guidelines for clean, maintainable code.
    """

    @staticmethod
    def run_multiplication(matrix_a: torch.Tensor, matrix_b: torch.Tensor) -> torch.Tensor:
        """Performs matrix multiplication (GEMM)."""
        return torch.matmul(matrix_a, matrix_b)

    @staticmethod
    def run_inversion(matrix_a: torch.Tensor) -> torch.Tensor:
        """Computes the inverse of a square matrix."""
        return torch.inverse(matrix_a)

    @staticmethod
    def run_determinant(matrix_a: torch.Tensor) -> torch.Tensor:
        """Computes the determinant of a square matrix."""
        return torch.linalg.det(matrix_a)

    @staticmethod
    def run_svd(matrix_a: torch.Tensor) -> tuple:
        """Computes the Singular Value Decomposition (SVD)."""
        return torch.linalg.svd(matrix_a)