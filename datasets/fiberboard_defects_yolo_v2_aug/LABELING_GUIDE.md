# 纤维板缺陷标注指南

## 标注工具推荐
- LabelImg: https://github.com/HumanSignal/labelImg
- CVAT: https://github.com/opencv/cvat
- LabelStudio: https://labelstud.io/

## 标注格式
使用 YOLO 格式：
```
class_id x_center y_center width height
```

说明：
- class_id: 0 (只有一类 defect)
- x_center, y_center: 边界框中心点（归一化到 0-1）
- width, height: 边界框宽高（归一化到 0-1）

## 标注要求
1. **矩形框标注**：使用矩形框（bounding box）
2. **边界准确**：框选要紧贴缺陷边缘
3. **完整性**：确保所有缺陷都被标注
4. **一致性**：同类缺陷标注标准保持一致

## 多边形转矩形框
如果团队使用多边形标注，使用 convert_polygon_to_rect.py 脚本自动转换。

## 标注流程
1. 打开标注工具
2. 导入 images/train/ 目录下的图片
3. 设置标注格式为 YOLO
4. 标注保存到 labels/train/ 目录（文件名与图片同名）
5. 同样处理 val 和 test 集

## 数据增强（训练时自动应用）
- 随机翻转（概率 0.5）
- 旋转（±15°）
- 亮度调整（±20%）
- Mosaic 增强
