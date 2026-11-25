from ultralytics import YOLO

if __name__ == '__main__':
    # 加载 YOLOv8 最小版模型
    model = YOLO('yolov8n.pt')

    # 开始训练！
    model.train(
        data='E:/DL_Learning/helmet_dataset_yolo/data.yaml', # 指向新的说明书
        epochs=30,       # 数据变多了，跑 30 轮
        imgsz=640,       
        batch=8,         # 一次喂 8 张
        device=0,
        workers=0        # 保持 0，防止 Windows 多进程崩溃
    )