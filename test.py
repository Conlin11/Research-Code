import torch

print("-" * 30)
print("1. PyTorch版本:", torch.__version__)
print("2. CUDA（显卡计算平台）是否可用:", torch.cuda.is_available())

if torch.cuda.is_available():
    x = torch.tensor([1.0, 2.0]).to("cuda")
    y = torch.tensor([3.0, 4.0]).to("cuda")
    print("4. 显卡上计算的测试结果:", x + y)
else:
    print("3. 目前使用的是 CPU")
print("-" * 30)