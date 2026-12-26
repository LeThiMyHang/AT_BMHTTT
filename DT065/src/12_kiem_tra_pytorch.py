
import torch
import sys
import platform
import os

print("Phien ban Python:", sys.version)
print("Phien ban PyTorch:", torch.__version__)
print("He dieu hanh:", platform.system())
print("CPU:", platform.processor())
print("So luong CPU logic:", os.cpu_count())

print("\nCUDA kha dung:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("Phien ban CUDA:", torch.version.cuda)
    print("So GPU:", torch.cuda.device_count())
    print("Ten GPU:", torch.cuda.get_device_name(0))
    
    memory = torch.cuda.get_device_properties(0).total_memory
    print("VRAM:", round(memory / 1024**3, 2), "GB")

    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("\nThiet bi huan luyen:", device)

# Kiem tra phep tinh tensor
a = torch.tensor([1.0, 2.0, 3.0]).to(device)
b = torch.tensor([4.0, 5.0, 6.0]).to(device)

print("Tensor A:", a)
print("Tensor B:", b)
print("Ket qua A + B:", a + b)

print("\nKiem tra PyTorch thanh cong")
