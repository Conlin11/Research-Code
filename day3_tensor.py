import torch

# 1. 创建一个一维张量
a = torch.tensor([1, 2, 3])
print("张量 a:", a)

# 2. 创建一个二维张量 (类似矩阵)
b = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("张量 b:", b)
print("张量 b 的形状:", b.shape)

# 3. 创建一个随机张量 (模拟随机初始化的网络权重)
c = torch.randn(4, 3, 32, 32)  # 生成一个形状为 [2, 3, 4] 的随机张量
print("随机张量 c 的形状:", c.shape)
print("随机张量 c 的第一个维度的大小:", c.shape[0])

# 4. 张量运算
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])
print("x + y:", x + y)
print("x * y:", x * y)
print("矩阵乘法 (点积):", torch.dot(x, y))

# 5. 将张量移到 GPU 上
device = "cuda" if torch.cuda.is_available() else "cpu"
x_gpu = x.to(device)
print("张量 x 所在的设备:", x_gpu.device)
print("张量 x 变回 CPU:", x_gpu.cpu().device)