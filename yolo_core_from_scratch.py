import torch
def calculate_iou(box1,box2):
    #1.计算交集的左上角和右下角坐标
    #交集左上角=两个框左上角坐标的最大值
    x1_inter=torch.max(box1[0],box2[0])
    y1_inter=torch.max(box1[1],box2[1])
    #交集右下角=两个框右下角坐标的最小值
    x2_inter=torch.min(box1[2],box2[2])
    y2_inter=torch.min(box1[3],box2[3])
    #2.计算交集面积（如果没有交集，宽或高为负数，面积应当为0
    inter_width=torch.clamp(x2_inter-x1_inter,min=0)
    inter_height=torch.clamp(y2_inter-y1_inter,min=0)
    inter_area=inter_width*inter_height
    #3.计算各自的面积
    area1=(box1[2]-box1[0])*(box1[3]-box1[1])
    area2=(box2[2]-box2[0])*(box2[3]-box2[1])
    #4.计算并集面积=面积1+面积2-交集面积
    union_area=area1+area2-inter_area
    #5.计算Iou（防止除以0，加上一个极小数1e-6）
    iou=inter_area/(union_area+1e-6)
    return iou
#测试阶段
if __name__=='__main__':
    #假设真实框在（10，10）到（50，50），预测框偏了一点在（30，30）到（70，70）
    ture_box=torch.tensor([10.0,10.0,50.0,50.0])
    pred_box=torch.tensor([30.0,30.0,70.0,70.0])
    iou_score=calculate_iou(ture_box,pred_box)
    print(f"计算出得到的Iou值为：{iou_score:.4f}")
