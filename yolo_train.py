from ultralytics import YOLO

if __name__ == '__main__':
    # 加载 YOLOv8 最小版模型
    model = YOLO('yolov8n.pt')

    # 开始训练
    model.train(
        data='E:/DL_Learning/yolo_dataset/data.yaml',   #指向说明书
        epochs=10,     #训练10轮（因为图片很少，很快）  
        imgsz=640,       #图片放缩到640×640
        batch=4,         #因为只有16张训练图，一次喂4张
        device=0,      #强制使用显卡
        workers=0  # 关闭多进程，解决Windows报错
    )