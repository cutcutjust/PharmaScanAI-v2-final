"""
PharmaScan AI (药典智析) - OCR处理模块
负责图像文字识别

本模块提供基于PaddleOCR的中文药典图像文字识别功能，支持按药品/方法名处理图像。
"""

import sys
import io
import os
import re
from typing import List, Dict, Any, Optional
from paddleocr import PaddleOCR
import cv2
import numpy as np

# 导入配置
from config import (
    logger, 
    PROJECT_ROOT, 
    SPLIT_DIR, 
    TEXT_DIR, 
    SUPPORTED_IMAGE_FORMATS
)

# 解决中文乱码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

class OCRProcessor:
    """OCR处理器类 - 负责图像文字识别"""
    
    def __init__(self, use_gpu: bool = False, use_textline_orientation: bool = True):
        """初始化OCR处理器
        
        Args:
            use_gpu: 是否使用GPU加速
            use_textline_orientation: 是否启用文本方向分类
        """
        logger.info("初始化OCR处理器")
        
        # 确保TEXT目录存在
        if not os.path.exists(TEXT_DIR):
            os.makedirs(TEXT_DIR)
            logger.info(f"创建目录: {TEXT_DIR}")
        
        # 初始化PaddleOCR
        self.ocr = PaddleOCR(
            lang="ch",                                # 语言：中文
            use_textline_orientation=use_textline_orientation,  # 启用文本方向分类
            cpu_threads=4,                            # CPU线程数
        )
        
        logger.info("OCR处理器初始化完成")

    def advanced_preprocess_blurry_image(self, image_path):
        """针对模糊图像的高级预处理
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            处理后的图像，如果处理失败则返回None
        """
        try:
            # 使用二进制模式读取图像，避免编码问题
            with open(image_path, 'rb') as f:
                img_array = np.asarray(bytearray(f.read()), dtype=np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.error(f"读取图像时出错: {str(e)}")
            return None
        
        # 检查图像是否成功加载
        if img is None:
            logger.error(f"错误：无法加载图像 '{image_path}'，请检查文件路径是否正确")
            return None
        
        # 去噪声处理
        denoised = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
        
        # 锐化增强
        kernel_sharpen = np.array([
            [-1, -1, -1, -1, -1],
            [-1,  2,  2,  2, -1],
            [-1,  2,  9,  2, -1],
            [-1,  2,  2,  2, -1],
            [-1, -1, -1, -1, -1]
        ]) / 9.0
        sharpened = cv2.filter2D(denoised, -1, kernel_sharpen)
        
        # 自适应对比度增强
        lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
        cl = clahe.apply(l_channel)
        enhanced = cv2.merge((cl, a, b))
        final_img = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return final_img

    def recognize_chinese_text(self, image_path):
        """使用PaddleOCR识别中文文字
        
        Args:
            image_path: 图像文件路径
            
        Returns:
            识别出的文本字符串
        """
        # 使用高级预处理
        processed_img = self.advanced_preprocess_blurry_image(image_path)
        if processed_img is None:
            return "图像处理失败，请检查文件路径是否正确"
        
        # OCR识别
        try:
            result = self.ocr.predict(processed_img)
        except Exception as e:
            logger.error(f"OCR识别失败: {str(e)}")
            return f"OCR识别失败: {str(e)}"
        
        # 提取识别结果
        all_texts = []
        
        # 检查结果是否为列表类型
        if isinstance(result, list):
            # 遍历结果中的每个元素
            for line in result:
                # 检查line是否为列表/元组类型，并且长度至少为2
                if isinstance(line, (list, tuple)) and len(line) >= 2:
                    # 安全地访问line[1]
                    if isinstance(line[1], tuple) and len(line[1]) >= 1:
                        text = line[1][0]
                        all_texts.append(text)
                # 检查是否为字典类型（PaddleOCR 3.x返回字典）
                elif isinstance(line, dict) and 'rec_texts' in line:
                    # 过滤低置信度结果
                    for i, (text, score) in enumerate(zip(line['rec_texts'], line['rec_scores'])):
                        if score > 0.5:  # 置信度阈值
                            all_texts.append(text)
                # 兼容旧版本的对象属性访问方式
                elif hasattr(line, 'rec_texts'):
                    for i, (text, score) in enumerate(zip(line.rec_texts, line.rec_scores)):
                        if score > 0.5:  # 置信度阈值
                            all_texts.append(text)
        
        return '\n'.join(all_texts)

    def extract_group_name(self, filename):
        """从文件名中提取分组名称
        
        Args:
            filename: 文件名
            
        Returns:
            分组名称
        """
        # 移除扩展名
        basename = os.path.splitext(filename)[0]
        # 按下划线分割，取第一部分作为分组名
        parts = basename.split('_')
        if parts:
            return parts[0]
        return "未分类"  # 默认分组名

    def save_text_to_file(self, text, filename, group_name):
        """将识别的文本保存到文件中
        
        Args:
            text: 要保存的文本
            filename: 文件名
            group_name: 分组名称
            
        Returns:
            (bool, str): 保存是否成功，文件路径
        """
        # 创建分组目录
        group_dir = os.path.join(TEXT_DIR, group_name)
        if not os.path.exists(group_dir):
            os.makedirs(group_dir)
            logger.info(f"创建分组目录: {group_dir}")
        
        # 构建完整的文件路径
        file_path = os.path.join(group_dir, filename)
        
        # 保存文本到文件
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)
            logger.info(f"文本已保存到: {file_path}")
            return True, file_path
        except Exception as e:
            logger.error(f"保存文本到文件时出错: {str(e)}")
            return False, None

    def get_filtered_images(self, image_dir, filter_name):
        """获取指定目录下包含特定名称的图片文件
        
        Args:
            image_dir: 图像目录
            filter_name: 过滤名称
            
        Returns:
            List[str]: 图像文件路径列表
        """
        if not os.path.exists(image_dir):
            logger.error(f"错误：目录 '{image_dir}' 不存在")
            return []
        
        # 获取所有支持的图片文件
        image_files = []
        for file in os.listdir(image_dir):
            file_path = os.path.join(image_dir, file)
            if os.path.isfile(file_path) and os.path.splitext(file)[1].lower() in SUPPORTED_IMAGE_FORMATS:
                # 只包含匹配名称的文件
                if filter_name in file:
                    image_files.append(file_path)
        
        # 自然排序（考虑数字部分）
        def natural_sort_key(s):
            # 提取文件名（不含路径）
            filename = os.path.basename(s)
            # 将数字部分转换为整数进行比较
            return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', filename)]
        
        # 按自然排序返回图片路径列表
        return sorted(image_files, key=natural_sort_key)

    def process_images(self, image_paths, item_name):
        """处理图像列表，进行OCR识别并保存文本
        
        Args:
            image_paths: 图像文件路径列表
            item_name: 项目名称（药品或方法名）
            
        Returns:
            List[str]: 生成的文本文件路径列表
        """
        if not image_paths:
            logger.warning(f"没有提供图像路径")
            return []
        
        total_files = len(image_paths)
        logger.info(f"开始处理 {total_files} 个图像文件")
        
        text_files = []
        
        # 遍历处理每个图片
        for i, image_path in enumerate(image_paths):
            file_name = os.path.basename(image_path)
            logger.info(f"处理 [{i+1}/{total_files}]: {file_name}")
            
            # 提取分组名称
            group_name = item_name  # 使用项目名称作为分组名
            
            # 识别文字
            text = self.recognize_chinese_text(image_path)
            
            # 获取文件名（不含扩展名）用于保存文本文件
            file_basename = os.path.splitext(file_name)[0]
            
            # 保存文本到文件
            if text:
                # 创建文本文件名
                text_filename = f"{file_basename}.txt"
                # 保存文本
                success, file_path = self.save_text_to_file(text, text_filename, group_name)
                if success:
                    text_files.append(file_path)
        
        logger.info(f"总共处理了 {total_files} 个图像文件，生成了 {len(text_files)} 个文本文件")
        return text_files
    
    def read_text_files(self, text_files):
        """读取多个文本文件并合并内容
        
        Args:
            text_files: 文本文件路径列表
            
        Returns:
            str: 合并后的文本
        """
        if not text_files:
            logger.warning("没有提供文本文件")
            return ""
        
        combined_text = []
        
        for file_path in text_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        combined_text.append(content)
            except Exception as e:
                logger.error(f"读取文件 {file_path} 时出错: {str(e)}")
        
        return "\n\n".join(combined_text)