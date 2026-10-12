#特点：无序、不重复
my_set={1,2,2,3,4,4}
print("去重后的集合:",my_set)
#求交集、并集
set_a={1,2,3}
set_b={3,4,5}
print("交集:",set_a & set_b)
print("并集:",set_a | set_b)
#字符串
text="Hello Pytorch Deep Learning"
print("切片:",text[0:5])  #取前五个字符
print("分割:",text.split(" "))  #按空格分割成列表
print("全大写:",text.upper())
#函数
def calculate_average(score_list):
    """计算平均分（模拟计算模型准确率）"""
    if len(score_list)==0:
        return 0
    return sum(score_list)/len(score_list)
scores=[85,90,78,92]
avg=calculate_average(scores)
print(f"平均分:{avg:.2f}")