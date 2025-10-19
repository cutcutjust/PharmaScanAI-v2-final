"""
PharmaScan AI (药典智析) - 图像处理模块
==================================

主要功能:
--------
本模块负责药典图像的处理和切分，主要实现将药典页面图像按左右两列进行切分，
以便后续OCR识别和文本提取。模块处理中文路径问题，并保证高质量图像输出。
支持批量处理指定药品/方法目录下的所有图像文件。

使用方法:
--------
1. 初始化图像处理器:
   ```python
   from image_processor import ImageProcessor
   processor = ImageProcessor()
   ```

2. 处理单个图像:
   ```python
   left_path, right_path = processor.split_image(
       image_path="path/to/image.png", 
       item_name="药品名称"
   )
   ```

3. 批量处理图像:
   ```python
   split_image_paths = processor.process_images_batch(
       image_paths=["path1.png", "path2.png"], 
       item_name="药品名称"
   )
   ```

4. 单独运行本模块(自动处理指定药品/方法的所有图像):
   ```
   python image_processor.py --name 药品名称
   ```

重要类和函数:
-----------
- ImageProcessor: 图像处理主类
  - split_image(): 将单个图像按左右两列切分
  - process_images_batch(): 批量处理多个图像
  - main(): 单独运行时的入口函数，自动处理指定药品/方法目录下的所有图像

依赖项和兼容性:
------------
- 依赖库: OpenCV (cv2), NumPy, os, pathlib, argparse
- 配置依赖: 使用config.py中的OUTPUT_DIR, SPLIT_DIR, SUPPORTED_IMAGE_FORMATS等配置
- 兼容性: 支持中文路径，解决了OpenCV读取中文路径的问题
- 输入格式: 支持常见图像格式 (PNG, JPG等，由SUPPORTED_IMAGE_FORMATS定义)
- 输出格式: PNG格式 (无损压缩)
- 目录结构: 输入图像应位于OUTPUT_DIR/药品名称/目录下，输出图像保存至SPLIT_DIR/药品名称/目录
"""

import cv2
import numpy as np
import os
import argparse
from pathlib import Path
from typing import Tuple, Optional, List
from config import logger, SPLIT_DIR, OUTPUT_DIR

class ImageProcessor:
    """图像处理类，负责图像切分和处理"""
    
    def __init__(self):
        """初始化图像处理器"""
        logger.info("初始化图像处理系统")
        print("正在初始化图像处理系统...")
    
    def split_image(self, image_path: str, item_name: str, output_dir: str = SPLIT_DIR) -> Tuple[Optional[str], Optional[str]]:
        """将图像按左右两列切分
        
        Args:
            image_path: 输入图像路径
            item_name: 药品或方法名称，用于创建子文件夹
            output_dir: 输出目录
            
        Returns:
            Tuple[Optional[str], Optional[str]]: 左右两部分图像的保存路径，失败则返回(None, None)
        """
        # 读取图像 - 使用numpy和open直接读取，解决中文路径问题
        try:
            with open(image_path, 'rb') as f:
                img_array = np.frombuffer(f.read(), np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is None:
                print(f"无法读取图像: {image_path}")
                logger.error(f"无法读取图像: {image_path}")
                return None, None
        except Exception as e:
            print(f"读取图像出错: {image_path}, 错误: {str(e)}")
            logger.error(f"读取图像出错: {image_path}, 错误: {str(e)}")
            return None, None
        
        # 获取图像尺寸
        height, width = img.shape[:2]
        
        # 计算中点
        mid_width = width // 2
        
        # 切分为左右两部分
        left_part = img[:, :mid_width]
        right_part = img[:, mid_width:]
        
        # 获取文件名（不含扩展名）
        file_name = Path(image_path).stem
        
        # 创建药品/方法专属的子文件夹
        item_output_dir = os.path.join(output_dir, item_name)
        os.makedirs(item_output_dir, exist_ok=True)
        
        # 保存切分后的图像到药品/方法专属的子文件夹
        left_output_path = os.path.join(item_output_dir, f"{file_name}_left.png")
        right_output_path = os.path.join(item_output_dir, f"{file_name}_right.png")
        
        # 使用imencode和文件写入来保存图像，解决中文路径问题
        try:
            # 使用高质量参数
            encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 0]  # 0表示无压缩，最高质量
            
            _, left_encoded = cv2.imencode('.png', left_part, encode_params)
            with open(left_output_path, 'wb') as f:
                f.write(left_encoded)
                
            _, right_encoded = cv2.imencode('.png', right_part, encode_params)
            with open(right_output_path, 'wb') as f:
                f.write(right_encoded)
                
            print(f"✓ 已将图像 {image_path} 切分为左右两部分并保存到 {item_name} 文件夹")
            logger.info(f"已将图像 {image_path} 切分为左右两部分并保存")
            return left_output_path, right_output_path
        except Exception as e:
            print(f"✗ 保存图像出错: {str(e)}")
            logger.error(f"保存图像出错: {str(e)}")
            return None, None

    def process_images_batch(self, image_paths: List[str], item_name: str, output_dir: str = SPLIT_DIR) -> List[str]:
        """处理多个图像，进行左右切分（为了与main.py兼容保留的接口）
        
        Args:
            image_paths: 输入图像路径列表
            item_name: 药品或方法名称，用于创建子文件夹
            output_dir: 输出目录
            
        Returns:
            List[str]: 所有切分后图像的路径列表
        """
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 创建药品/方法专属的子文件夹
        item_output_dir = os.path.join(output_dir, item_name)
        os.makedirs(item_output_dir, exist_ok=True)
        print(f"✓ 创建药品/方法专属子文件夹: {item_output_dir}")
        logger.info(f"创建药品/方法专属子文件夹: {item_output_dir}")
        
        # 处理每个图像
        split_image_paths = []
        for image_path in image_paths:
            left_path, right_path = self.split_image(image_path, item_name, output_dir)
            if left_path and right_path:
                split_image_paths.extend([left_path, right_path])
        
        print(f"✓ 共处理 {len(image_paths)} 个图像，生成 {len(split_image_paths)} 个切分图像，保存在 {item_name} 文件夹")
        logger.info(f"共处理 {len(image_paths)} 个图像，生成 {len(split_image_paths)} 个切分图像")
        return split_image_paths


def main():
    """主函数 - 单独运行时的入口点"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="PharmaScan AI - 图像处理模块")
    parser.add_argument("--name", type=str, required=True, help="药品或方法名称")
    
    args = parser.parse_args()
    
    # 初始化图像处理器
    processor = ImageProcessor()
    
    # 从config.py中获取输入和输出目录
    from config import OUTPUT_DIR, SPLIT_DIR, SUPPORTED_IMAGE_FORMATS
    
    # 查找药品/方法对应的图像文件
    item_dir = os.path.join(OUTPUT_DIR, args.name)
    if not os.path.exists(item_dir):
        print(f"\n✗ 未找到药品/方法对应的图像目录: {item_dir}")
        return
    
    # 获取目录中的所有图像文件
    image_files = []
    for file in os.listdir(item_dir):
        file_path = os.path.join(item_dir, file)
        if os.path.isfile(file_path) and any(file.lower().endswith(ext) for ext in SUPPORTED_IMAGE_FORMATS):
            image_files.append(file_path)
    
    if not image_files:
        print(f"\n✗ 在 {item_dir} 目录中未找到图像文件")
        return
    
    print(f"\n开始处理 {args.name} 的图像，共 {len(image_files)} 个文件")
    print(f"输出目录: {SPLIT_DIR}")
    
    # 处理所有图像
    processed_count = 0
    for image_path in image_files:
        left_path, right_path = processor.split_image(image_path, args.name, SPLIT_DIR)
        if left_path and right_path:
            processed_count += 1
    
    if processed_count > 0:
        print(f"\n✓ 处理成功! 共处理 {processed_count} 个图像")
        print(f"输出目录: {os.path.join(SPLIT_DIR, args.name)}")
    else:
        print(f"\n✗ 处理失败! 未能成功处理任何图像")


if __name__ == "__main__":
    main()