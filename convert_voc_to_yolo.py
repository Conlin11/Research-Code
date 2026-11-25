import os
import xml.etree.ElementTree as ET
import shutil

# ================= 配置区 =================
dataset_dir = 'E:/DL_Learning/helmet_dataset_v2/HelmetDataset-VOC'
output_dir = 'E:/DL_Learning/helmet_dataset_yolo'
classes = ["no helmet", "motor", "number", "with helmet"]
# =========================================

def convert_box(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)

def process_split(split_name):
    print(f"正在处理 {split_name} 文件夹...")
    
    # 注意这里：直接找你的 'labels' 文件夹
    xml_dir = os.path.join(dataset_dir, split_name, 'labels') 
    img_dir = os.path.join(dataset_dir, split_name, 'images')
    
    out_img_dir = os.path.join(output_dir, split_name, 'images')
    out_lbl_dir = os.path.join(output_dir, split_name, 'labels')
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    if not os.path.exists(xml_dir):
        print(f"警告：找不到 {xml_dir}，请检查路径！")
        return

    # 遍历里面的所有文件
    for file_name in os.listdir(xml_dir):
        xml_path = os.path.join(xml_dir, file_name)
        if os.path.isdir(xml_path): continue
        
        # 找对应的图片
        img_name = file_name.split('.')[0] + '.jpg'
        if not os.path.exists(os.path.join(img_dir, img_name)):
            img_name = file_name.split('.')[0] + '.png'
            
        if os.path.exists(os.path.join(img_dir, img_name)):
            shutil.copy(os.path.join(img_dir, img_name), os.path.join(out_img_dir, img_name))
        else:
            continue 

        # 强行解析 XML（无视它的后缀名到底是啥）
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except Exception as e:
            print(f"解析失败: {file_name}，报错信息: {e}")
            continue

        size = root.find('size')
        if size is None: continue
        w = int(size.find('width').text)
        h = int(size.find('height').text)

        # 生成 YOLO 需要的 txt 文件
        txt_name = file_name.split('.')[0] + '.txt'
        out_file = open(os.path.join(out_lbl_dir, txt_name), 'w')
        
        for obj in root.iter('object'):
            cls = obj.find('name').text
            if cls not in classes: continue
            cls_id = classes.index(cls)
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), 
                 float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
            bb = convert_box((w, h), b)
            out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')
        out_file.close()

if __name__ == '__main__':
    process_split('train')
    process_split('val')
    print("转换完毕！去 helmet_dataset_yolo 看看吧！")