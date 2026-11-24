import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# ================= 1. 核心组件：多头自注意力 (Self-Attention) =================
class SelfAttention(nn.Module):
    #C（embed_dim,即隐藏层维度）=64，num_heads=4(所以每个头的维度=64/4=16)
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        # 定义 Q, K, V 的线性映射层
        # 输入维度64，输出维度64×3=192（因为一次性要把q,k,v都生成出来，故要乘3）
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        # 最后的输出融合层：把多头拼接后的64维，再映射回64维
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.num_heads = num_heads
        self.embed_dim = embed_dim

    def forward(self, x):
        B, N, C = x.shape # B: Batch, N: Patch数量+1(CLS), C: 维度(64)，此时x的形状为【B,65,6】
        
        # 1. 生成 Q, K, V (一次性算出来，然后切分)
        # self(x)先把输入x映射成Q,K,V（形状是【B,65,192】，因为64×3=192）
        # reshape():"切块"，把64维，切成了4份，每份16维，此时x的形状为【B，65，3，4，16】
        # permute()：为了让pytorch能同时并行计算4个头，它把头的维度提了出来。此时q的形状变成了【3,B,4,65,16】
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] # 各自的形状: [B, 4, 65, 16]

        # 2. 计算注意力得分 (Q * K^T / sqrt(d_k))
        #刚才已经按头分好了，这里的矩阵乘法是4个头同时在做，互不干扰
        attn = (q @ k.transpose(-2, -1)) * (self.embed_dim ** -0.5) #k的最后两维【65，16】转置成【16，65】，相乘后形状为【B，4，65，65】
        attn = attn.softmax(dim=-1) #  Softmax 归一化
        #print("注意力得分矩阵的形状：",attn.shape)
        
        # 3. 加权求和 (乘 V)
        #拼接：四个头各自算完，每个头拿出一个16维的结果，4个拼在一起，又变回64维，此时形状为【B，65，64】
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        
        # 4. 拼接后经过线性层，完成信息的全局融合，形状还是【B，65，64】
        x = self.proj(x)
        return x

# ================= 2. 核心组件：Transformer Block =================
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)   #层归一化，不改变形状
        self.attn = SelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        # FFN (前馈神经网络)：先把维度放大4倍（64->256），再缩回来（256->64）
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),   #激活函数
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, x):
        # 输入x的形状：【B，65，64】
        # 核心魔法：残差连接 (x = x + sublayer(x)) 
        # 1. 注意力 + 残差，先做norm，再做注意力，最后加上残差连接
        x = x + self.attn(self.norm1(x))
        # 2. FFN + 残差，先做norm，再做FFN，最后加上残差连接
        x = x + self.mlp(self.norm2(x))
        return x  #输出形状【B，65，64】

# ================= 3. 组装 ViT 网络 =================
class SimpleViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_channels=3, num_classes=10, embed_dim=64, depth=2, num_heads=4):
        super().__init__()
        # 计算切块后的数量 (32x32 切成 4x4 的小块，一共有 8x8 = 64 个块)
        self.num_patches = (img_size // patch_size) ** 2
        
        # 切块映射：用卷积层实现，kernel_size 和 stride 都等于 patch_size，完美切块！
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        # [CLS] Token：分类令牌，一个可学习的参数，专门用来汇总全局信息的特殊字符，形状【1，1，64】
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # 位置编码：告诉模型谁在左边，谁在右边，形状【1，65，64】
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        
        # 堆叠两个Transformer Block
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads) for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)  #最后的归一化
        # 最后的分类头：把64维映射成10个类别的得分。形状变化【B,64】->【B，10】
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.shape[0]
        # 1. 切块并映射： [B, 3, 32, 32] -> 经过卷积 -> [B, 64, 8, 8]
        # 64是通道，8×8是网格大小，刚好等于切出了64个块
        x = self.patch_embed(x) 
        # 拉平： [B,64,8,8] -> flatten(2) -> [B, 64, 64] ,然后转置：[B,64,64] -> [B,64块,64维]
        x = x.flatten(2).transpose(1, 2) 
        
        # 2. 加上 CLS Token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1) # 拼接到最前面：[B,1,64]和[B,64,64]拼成[B, 65, 64]
        
        # 3. 加上位置编码
        x = x + self.pos_embed
        
        # 4. 送入 Transformer Block
        x = self.blocks(x)  #形状依旧是[B,65,64]
        x = self.norm(x)
        
        # 5. 只取所有batch的第 0 个位置（CLS Token）的结果去做分类
        cls_out = x[:, 0]   #形状从[B.65,64]变为[B.64]
        # 分类头：[B,64]经过Linear(64,10)变成[B,10](每张图10个类别得分)
        return self.head(cls_out)

# ================= 4. 训练代码 =================
if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    # 为了跑得快，我们用 Subset 只取 5000 张图测试
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainset = torch.utils.data.Subset(trainset, range(5000))
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
    # 准备测试集数据
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testset = torch.utils.data.Subset(testset, range(1000)) # 只取前1000张当测试集
    testloader = torch.utils.data.DataLoader(testset, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 实例化我们 ViT
    model = SimpleViT().to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("--- 开始训练 ViT ---")
    for epoch in range(3):
        model.train()
        running_loss = 0.0
        for i, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if i % 20 == 19:
                print(f"Epoch {epoch+1}, Batch {i+1}, Loss: {running_loss/20:.4f}")
                running_loss = 0.0
    print("\n--- 开始测试 ---")
    model.eval() # 告诉模型：现在是测试模式
    correct = 0
    total = 0
    with torch.no_grad(): # 测试不需要算梯度，省显存
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"ViT 测试集准确率: {100 * correct / total:.2f}%")     