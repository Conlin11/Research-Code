#导入工具箱。导入PyTorch核心库。里面包含了张量（Tensor）的定义，以及所有底层逻辑数学运算。
import torch
#导入神经网络模块（Neural Network）。nn是它的别名。里面包含了现成的网络层，不需要从零开始写数学公式。
import torch.nn as nn
#导入优化器模块。里面包含了SGD、Adam等各种优化器，负责根据梯度修改参数。
import torch.optim as optim
#torchvision是专门处理计算机视觉（图片、视频）的工具箱，里面自带了CIFAR-10数据集，而transforms是用来对图片做预处理的（比如变成张量）。
import torchvision
import torchvision.transforms as transforms
#导入画图工具matplotlib
import matplotlib.pyplot as plt
#数据准备
#Compose:意思是把下面两件事组合起来，按顺序执行。
#To Tensor（）：把电脑里的普通图片（PIL格式，像素是0-255之间的整数），装换成PyTorch的张量，并把像素值压缩到0-1之间。
transform=transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)) #标准化（归一化）。
]) 
#下载并加载数据集：把CIFAR-10的数据装进Dataloader
#transform=transform表示把刚才写好的“变成张量并归一化”的操作应用在这些图片上。
#这里的Dataloader就是负责“打包”的，batch_size=64表示一次喂64张图
trainset=torchvision.datasets.CIFAR10(root='./data',train=True,download=True,transform=transform)
trainloader=torch.utils.data.DataLoader(trainset,batch_size=64,shuffle=True)
#测试集也同理
testset=torchvision.datasets.CIFAR10(root='./data',train=False,download=True,transform=transform)
testloader=torch.utils.data.DataLoader(trainset,batch_size=64,shuffle=False)
#搭建网络模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN,self).__init__()
        #卷积层：输入3通道（红绿蓝），输出16个通道（16个卷积核），卷积核3×3，边缘填了一圈0
        self.conv1=nn.Conv2d(in_channels=3,out_channels=16,kernel_size=3,padding=1)
        #池化层：2×2窗口，每次跳2格，会把特征图长宽各缩小一半（32×32变成16×16）
        self.pool=nn.MaxPool2d(kernel_size=2,stride=2)
        #全连接层：经过前面的卷积和池化，数据形状是【通道数16，长16，宽16】。全连接层要求数据是一维的，需要把三个数乘起来，即全连接层的输入大小是4096，输出10个类别
        self.fc1=nn.Linear(16*16*16,10)
    #前向传播，数据从这开始流水线加工
    def forward(self,x):
        x=self.conv1(x)    #数据进入卷积层，找特征
        x=torch.relu(x)     #激活函数，把负数变成0
        x=self.pool(x)     #池化层，浓缩特征，尺寸减半
        #展平，x.size(0)是取当前张量【64，116，16，16】的第0维即批次大小（64），-1是让PyTorch自己算剩下的维度（也就是把16*16*16拉直成4096的列向量，变成【64，4096】的形状）
        x=x.view(x.size(0),-1)    #x.view即重新排列数字，但不改变数字本身
        x=self.fc1(x)      #通过全连接层，吐出10个Logits得分
        return x
#配置优化器和损失函数
model=SimpleCNN()   #按照上面的“图纸”（SimpleCNN)，造一台真的模型机器出来
criterion=nn.CrossEntropyLoss()  #用交叉熵损失算差异
#使用Adam优化器，把模型里所有需要修改的权重（参数）全部交给Adam，学习率Ir=0.001，每次修改步长0.001
optimizer=optim.Adam(model.parameters(),lr=0.001)
loss_history=[]  #准备一个空列表，用来收集每次的loss
#训练闭环
print("---开始训练CIFAR-10 ---")
for epoch in range(2):    #训练2轮
    model.train()         #告诉模型：现在是训练模式
#每次从trainloader里拿数据。每次拿64张图（image)和64个对应的正确答案（Labels).
#images就是这64张图片的集合，它的形状是【64，3，32，32】；Labels形状是【64】，装的是64个数字（0到9）之间
for i, (images,labels) in enumerate(trainloader):
    optimizer.zero_grad()   #清空上一轮的梯度
    outputs=model(images)   #前向传播：算预测结果。把图片送进刚才定义的网络，得到outputs（形状是【64，10】）
    loss=criterion(outputs,labels)  #算loss，拿outputs与labels对比
    loss_history.append(loss.item())  #把当前的loss值存进列表
    loss.backward()  #反向传播：追究责任，算梯度，并挂在每个参数身上
    optimizer.step()   #优化器更新：根据责任改参数，对全网络参数进行微调
    #打印日志，看loss是否在下降
    if i % 200 ==0:
        print(f"Epoch{epoch+1},Batch{i},Loss:{loss.item():.4f}")
#验证与测试
print("\n---开始测试模型---")
model.eval()  #告诉模型：现在是测试模式
correct=0
total=0
with torch.no_grad():  #测试时，只需要前向传播，不需要任何计算图和求导
    for images,labels in testloader:
        outputs=model(images)
        _,predicted=torch.max(outputs.data,1) #在十个得分中找出最大的那个数字。_是那个最大值，predicted是那个最大值所在的索引（索引是多少，就代表预测的类别是多少）
        total+=labels.size(0)
        correct+=(predicted==labels).sum().item() #累加总数和预测正确的数量
print(f"测试集的准确率：{100*correct/total:.2f}%")
#画出折线图
plt.plot(loss_history)
plt.title("CIFAR-10 Training Loss")
plt.xlabel("Iterations (Batches)")
plt.ylabel("Loss")
plt.savefig("loss_curve.png")  #把图保存成图片
plt.show()  #在屏幕上展示出来
