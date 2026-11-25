import torch
import torch.nn as nn
import torch.optim as optim
# 导入模型
from test_detector import SimpleDetector 

if __name__ == '__main__':
    # 1. 实例化模型（假设要分3个类：猫、狗、鸟）
    model = SimpleDetector(num_classes=3)
    
    # 2. 定义三种不同的 Loss 函数
    # 坐标 Loss：使用均方误差（MSE），即（预测值-真实值）² ，计算预测框和真实框差了多少
    loss_box_fn = nn.MSELoss()
    # 置信度 Loss：使用带 Sigmoid （防止数值爆炸）的二元交叉熵（BCE），看模型猜“有没有目标”准不准
    loss_conf_fn = nn.BCEWithLogitsLoss()
    # 类别 Loss：使用交叉熵（CrossEntropy），看模型分类准不准
    loss_cls_fn = nn.CrossEntropyLoss()
    
    # 3. 定义优化器，把模型里所有的参数都交给它更新
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # ================= 模拟一次训练过程 =================
    print("--- 开始训练 ---")
    
    # 假装有一张 64x64 的彩色图片
    image = torch.randn(1, 3, 64, 64) 
    
    # 假装这张图的“真实标签”（Ground Truth）：
    # 真实坐标：中心点在 (0.5, 0.5)，宽 0.2，高 0.3
    # 真实类别：假设图片里是一只狗（索引为 1）
    target_box = torch.tensor([[0.5, 0.5, 0.2, 0.3]], dtype=torch.float32)   #数据类型是32位的浮点数
    target_conf = torch.tensor([1.0], dtype=torch.float32) # 确实有目标，置信度设为 1.0
    target_cls = torch.tensor([1], dtype=torch.long)       # 类别是 1（狗），数据类型是64位的整数
    
    # 4. 【前向传播】让模型看图，输出 8 个数字
    # 输出形状是 [1, 8]，1 是 batch_size，8 是预测值
    output = model(image) 
    
    # 5. 【拆解预测结果】把连续的 8 个数字切开
    # 注意切片语法：[行范围, 列范围]，冒号代表这一行的所有批次
    pred_box = output[:, 0:4]  # 取第 0 到第 3 列（形状变成 [1, 4]）
    pred_conf = output[:, 4]   # 取第 4 列（形状变成 [1]）
    pred_cls = output[:, 5:]   # 取第 5 到最后列（形状变成 [1, 3]）
    
    # 6. 【计算三个 Loss】
    # 比较预测坐标和真实坐标的差距
    loss_box = loss_box_fn(pred_box, target_box)
    
    # 比较预测置信度(原始得分)和真实置信度(1.0)的差距
    loss_conf = loss_conf_fn(pred_conf, target_conf) 
    
    # 比较预测类别得分和真实类别索引的差距
    loss_cls = loss_cls_fn(pred_cls, target_cls) 
    
    # 7. 【核心！合并总 Loss】
    # YOLO 实际训练时，通常会通过乘以不同的系数（比如 5.0, 1.0, 2.0）来平衡这三者的重要性
    # 这里简单一点，直接等权相加
    total_loss = loss_box + loss_conf + loss_cls
    
    # 8. 【反向传播与参数更新】
    # 8.1 清空上一轮的梯度
    optimizer.zero_grad()
    # 8.2 根据总 Loss，自动计算所有参数的梯度（追责）
    total_loss.backward()
    # 8.3 优化器根据梯度，修改模型里的 300 多万个参数（改错）
    optimizer.step()
    
    # 打印一下结果
    print(f"坐标 Loss: {loss_box.item():.4f}")
    print(f"置信度 Loss: {loss_conf.item():.4f}")
    print(f"类别 Loss: {loss_cls.item():.4f}")
    print(f"------> 总 Loss: {total_loss.item():.4f}")
    print("参数已更新，模型变聪明了一点点！")