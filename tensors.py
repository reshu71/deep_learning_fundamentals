import torch

# 1. Scalar
scalar = torch.tensor(42)
print(f"Scalar Shape: {scalar.shape} (Rank {scalar.ndim})")

# 2. Vector
vector = torch.tensor([1.0, 2.0, 3.0])
print(f"Vector Shape: {vector.shape} (Rank {vector.ndim})")

# 3. Matrix
matrix = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(f"Matrix Shape: {matrix.shape} (Rank {matrix.ndim})")

# 4. The 3D Tensor (Batch of Images)
# torch.randn generates random numbers from a normal distribution
images = torch.randn(5, 10, 10) 
print(f"Batch Shape: {images.shape} (Rank {images.ndim})")
# print(images)