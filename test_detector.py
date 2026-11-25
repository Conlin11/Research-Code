#假设要检测3个类别：0：猫、1：狗、2：鸟。
#目标检测的任务：输出【x_center,y_center,width,height,confidence,class_0,class_1,class_2]
import torch
import torch.nn as nn
#定义一个叫做SimpleDetector的网络
class SimpleDetector(nn.Module):
    #__init__用来定义网络层，假设有3个类别
    def __init__(self,num_classes=3):
        super(SimpleDetector,self).__init__()
        #self.features是一条特征提取的流水线
        #用nn.Sequential,把里面的层按顺序串起来
        self.features=nn.Sequential(
            #1.二维卷积层。输入的图片是彩色RGB，所以in_channels=3
            #用16个卷积核（输出16个特征图），所以out_channels=16
            #卷积核的大小是3×3，padding=1是为在图片边缘补一圈0，让输出的长宽不变
            nn.Conv2d(in_channels=3,out_channels=16,kernel_size=3,padding=1),
            #2.激活函数，把负数变成0，正数保留（加入非线性）
            nn.ReLU(),
            #3.最大池化层。窗口的大小是2，每次跳2步。会把图片的长和宽缩小一半
            nn.MaxPool2d(kernel_size=2),
            #4.再接一层卷积层，提取更高级的特征。这次输入的是上一层的16，输出扩大到32
            nn.Conv2d(in_channels=16,out_channels=32,kernel_size=3,padding=1),
            #5.再次激活
            nn.ReLU(),
            #6.第二次池化
            nn.MaxPool2d(kernel_size=2)
        )
        #假设进来的图片大小是【3，64，64】（3通道，高64，宽64）
        #经过一次池化：变成【16，32，32】
        #经过两次池化：变成【32，16，16】
        #7.把多维数据变成一维进入全连接层
        self.flatten=nn.Flatten()
        #8.全连接层（线性层）
        #输入维度=通道数32*高16*宽16=8192个特征
        #输出维度=4(坐标)+1（置信度）+3（类别数）
        self.fc=nn.Linear(in_features=32*16*16,out_features=5+num_classes)
    #前向传播
    def forward(self,x):
        #数据x进入特征流水线
        x=self.features(x)  
        x=self.flatten(x)
        output=self.fc(x)     #打分，输出的是8个数字
        #得出结果
        return output
#测试
if __name__=='__main__':
    model=SimpleDetector(num_classes=3)    
    dummy_image=torch.randn(1,3,64,64)    #假装生成一张图片（形状：【1张图，3通道，64高，64宽】
    result=model(dummy_image)       #把图片放进模型（执行前向传播）
    out=result[0]
    print("模型输出的8个数字：",out)
    #拆开得到的8个数字
    bbox=out[0:4]    #前4个是坐标
    conf=out[4]      #第5个是置信度
    cls_scores=out[5:]   #后3个是类别得分
    print(f"预测的坐标：{bbox}")
    print(f"置信度：{torch.sigmoid(conf):.4f}")   #用sigmoid把置信度压到0-1之间
    print(f"类别分：{cls_scores}")
    #找出类别得分最高的那一个
    predicted_class=torch.argmax(cls_scores)
    print(f"模型预测的类别是：{predicted_class.item()}")  #输出0，1或2