# 变量与基本运算
learning_rate = 0.001
batch_size = 32
is_training = True

print("学习率:", learning_rate)

# 列表
batch_list = [16, 32, 64, 128]
print("批大小列表:", batch_list)
print("第一个批大小:", batch_list[0])

# 字典
config = {
    "model_name": "SimpleCNN",
    "epochs": 5,
    "lr": 0.01
}
print("配置项:", config["model_name"])

# 条件判断
current_accuracy = 0.75
if current_accuracy > 0.8:
    print("模型表现不错！")
else:
    print("还需继续训练。")

# 循环
print("--- 开始模拟训练 ---")
for epoch in range(1, 4):
    for batch_idx, bs in enumerate(batch_list):
        if bs > 64:
            break
        print(f"第 {epoch} 轮, 第 {batch_idx} 批数据, 批大小 {bs}")

# 函数
def calculate_loss(prediction, label):
    loss = (prediction - label) ** 2
    return loss

my_loss = calculate_loss(0.8, 1.0)
print("模拟Loss值:", my_loss)
def say_hello(name):
    print("hello,",name)
say_hello("Conlin")