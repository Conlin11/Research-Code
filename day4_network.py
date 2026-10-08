import torch
import torch.nn as nn

# 1. 定义一个简单的神经网络
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 第一层：输入 4 个特征，输出 8 个特征
        self.layer1 = nn.Linear(4, 8)
        # 激活函数 ReLU，给网络增加非线性
        self.relu = nn.ReLU()
        # 第二层：输入 8 个特征，输出 2 个特征（比如二分类）
        self.layer2 = nn.Linear(8, 2)

    # 2. 定义前向传播，也就是数据怎么流过网络
    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

# 3. 实例化模型
model = SimpleNet()
print("模型结构:\n", model)

# 4. 准备模拟输入数据 (假设 2 个样本，每个样本 4 个特征)
dummy_input = torch.randn(2, 4)  # 形状为 [B, features]
print("输入数据形状:", dummy_input.shape)

# 5. 把数据送入模型进行前向传播
output = model(dummy_input)
print("输出数据形状:", output.shape)