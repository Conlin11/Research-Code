from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 加载刚刚训练出来的模型
    # 路径指向刚才训练出来的 best.pt
    model = YOLO('E:/DL_Learning/runs/detect/train-2/weights/best.pt')
    
    # 2. 指定一张要预测的图片
    img_path = 'C:/Users/conti/Desktop/picture.png' 
    
    # 3. 开始预测
    results = model(img_path)
    
    # 4. 保存并展示结果
    # save_dir 会自动保存在当前目录下
    results[0].save('my_final_result.jpg') 
    results[0].show() # 弹窗显示画好框的图片