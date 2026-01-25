import torch
# 1. Setup the Tensors
# A = Batch of 2 inputs, each has 3 features (Shape: 2x3)
A = torch.tensor([[1.0, 2.0, 3.0], 
                  [4.0, 5.0, 6.0]])

# B = Weights mapping 3 features to 2 outputs (Shape: 3x2)
B = torch.tensor([[1.0, 0.0], 
                  [0.0, 1.0], 
                  [1.0, 1.0]])

# 2. Matrix Multiplication (The "Layer" Logic)
# (2x3) @ (3x2) -> Result should be (2x2)
# In PyTorch, we use the '@' symbol for matrix math

matmul_result =  A@B
print(f"Matrix Mul Shape: {matmul_result.shape}")
print(f"Matrix Mul Result:\n{matmul_result}")

# 3. The CRASH (Element-wise)
# Try to multiply (2x3) * (3x2) directly.
# This implies 'multiply index [0,0] by [0,0]', which works... 
# but eventually the shapes misalign.
try:
    crash = A * B
except RuntimeError as e:
    print(f"\nCRASH CAUGHT: {e}")