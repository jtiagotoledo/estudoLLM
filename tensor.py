import torch

tensor_3d = torch.randn(2, 3, 4) # Cria valores aleatórios
print(f"3D -> Shape: {tensor_3d.shape} | Rank: {tensor_3d.ndim} | Tipo: {tensor_3d.dtype} | valores: {tensor_3d}")
