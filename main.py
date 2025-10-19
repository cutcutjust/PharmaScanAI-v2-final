"""
PharmaScan AI (药典智析) - 主程序
====================

## 模块主要功能
本模块是PharmaScan AI (药典智析)的核心组件，实现了从药典PDF文件中提取、处理和结构化药品信息的完整流程。
主要功能包括：
1. PDF页面提取与定位 - 根据药品名称定位并提取相关页面
2. 图像处理与分割 - 将PDF页面转换为图像并进行优化处理
3. OCR文字识别 - 从图像中提取文字内容
4. 文本矫正处理 - 使用AI技术矫正OCR识别错误，包括英文名称和化学信息矫正
5. AI文本结构化 - 将矫正后的文本转换为结构化JSON数据
6. 数据查询功能 - 支持对已处理药品的信息进行查询

## 使用方法
本模块可通过命令行方式使用，支持以下参数：
- `--name`: 指定要处理的药品或检测方法名称（必需）

示例：
1. 处理任意项目（药品或检测方法）：
   ```
   python main.py --name 枸橼酸西地那非
   python main.py --name 维生素C
   python main.py --name 熔点测定法
   ```

也可以在Python代码中导入使用：
```python
from PharmaScanAI.main import PharmaScanAI

# 初始化系统
system = PharmaScanAI()

# 智能处理项目（自动判断类型）
result = system.process_item("阿莫西林")
result = system.process_item("熔点测定法")

# 查询已处理项目
result = system.query_item("阿莫西林")
```

## 重要类和函数
- `PharmaScanAI`: 主类，整合所有功能模块
  - `__init__()`: 初始化系统及各子模块
  - `process_item()`: 智能处理项目（自动判断类型）
  - `query_item()`: 查询已处理项目信息
- `main()`: 命令行入口函数

## 依赖项和兼容性要求
- Python 3.8+
- 外部依赖模块:
  - pdf_processor: PDF处理模块，依赖PyMuPDF
  - image_processor: 图像处理模块，依赖OpenCV和Pillow
  - ocr_processor: OCR识别模块，依赖PaddleOCR
  - text_processor: AI文本处理模块，依赖OpenAI API，负责文本分类和JSON结构化
  - textCorrection_processor: 文本矫正模块，使用AI技术和PubChem数据库进行文本矫正
  - json_processor: JSON处理模块，负责将矫正后的文本转换为结构化JSON数据

- 系统要求:
  - 内存: 至少8GB
  - 存储: 至少10GB可用空间（用于存储处理过程中的图像和文本文件）
  - GPU: 推荐使用GPU加速OCR处理（非必需）

- 配置文件:
  - 需要正确配置config.py中的API密钥和目录路径
  - 需要准备药典目录文件（CSV格式）

## 处理流程
1. **PDF提取**: 根据项目名称从药典PDF中提取相关页面
2. **图像处理**: 将PDF页面转换为高质量图像并进行分割
3. **OCR识别**: 使用PaddleOCR从图像中提取文字内容
4. **文本矫正**: 使用TextCorrectionProcessor进行：
   - 通用文本预处理
   - AI英文名称矫正（基于qwen-flash模型）
   - AI化学信息矫正（结合PubChem数据库）
5. **文本处理**: 使用TextProcessor进行：
   - 内容类型分类（药品/检测方法）
   - JSON结构化（基于qwen-flash模型）
6. **数据保存**: 将结构化数据保存为JSON格式
"""

import os
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

# 导入各个模块
from config import logger, CATALOG_FILE, API_KEY, OUTPUT_DIR, SPLIT_DIR, TEXT_DIR, TEXT_EXTRACT_DIR, TEXT_CORRECTED_DIR
from pdf_processor import PDFProcessor
from image_processor import ImageProcessor
from ocr_processor import OCRProcessor
from Extract_processor import ExtractProcessor
from textCorrection_processor import TextCorrectionProcessor
from json_processor import JsonProcessor

class PharmaScanAI:
    """药典定位系统主类 - 整合所有模块功能"""
    
    def __init__(self, catalog_path: str = CATALOG_FILE, api_key: str = API_KEY):
        """初始化药典定位系统"""
        print("\n" + "="*60)
        print("初始化药典定位系统 V6...")
        print("="*60)
        
        logger.info("初始化药典定位系统 V6")
        
        # 初始化各个子系统
        self.pdf_processor = PDFProcessor(catalog_path)
        self.image_processor = ImageProcessor()
        self.ocr_processor = OCRProcessor(use_gpu=False, use_textline_orientation=True)  # 启用文本方向分类器
        self.json_processor = JsonProcessor(api_key)
        self.extract_processor = ExtractProcessor(api_key)
        self.text_correction_processor = TextCorrectionProcessor()
        
        print("\n药典定位系统 V6 初始化完成！")
        print("="*60 + "\n")
        logger.info("药典定位系统 V6 初始化完成")
    

    
    def process_item(self, item_name: str) -> Optional[Dict[str, Any]]:
        """处理项目（统一处理药品或检测方法）
        
        Args:
            item_name: 项目名称
            
        Returns:
            Optional[Dict[str, Any]]: 处理后的JSON结构
        """
        print(f"\n开始处理项目: {item_name}")
        logger.info(f"开始处理项目: {item_name}")
        
        # 检查是否已存在
        existing_items = self.json_processor.get_existing_items()
        if item_name in existing_items:
            print(f"⚠ 项目 {item_name} 已存在，将直接返回现有数据")
            logger.info(f"项目 {item_name} 已存在，将直接返回现有数据")
            return self.query_item(item_name)
        
        # 1. 从PDF提取图像
        images = self.pdf_processor.extract_pages_as_images(item_name, output_format="PIL", dpi=600)
        if not images:
            print(f"✗ 无法提取项目 {item_name} 的页面")
            return None
        
        # 2. 保存图像
        image_paths = self.pdf_processor.save_images(images, item_name, OUTPUT_DIR)
        if not image_paths:
            print(f"✗ 无法保存项目 {item_name} 的图像")
            return None
        
        # 3. 切分图像
        split_image_paths = self.image_processor.process_images_batch(image_paths, item_name)
        if not split_image_paths:
            print(f"✗ 无法切分项目 {item_name} 的图像")
            return None
        
        # 4. OCR识别文字
        ocr_results = self.ocr_processor.process_images(split_image_paths, item_name)
        
        # 5. 使用ExtractProcessor提取内容
        self.extract_processor.extract_item_content(item_name)
        
        # 6. 使用TextCorrectionProcessor处理文本
        corrected_text = self.text_correction_processor.process_item(item_name)
        
        # 7. AI处理文本为JSON
        json_data = self.json_processor.process_text_to_json(item_name)
        if not json_data:
            print(f"✗ 无法处理项目 {item_name} 的文本")
            return None
        
        # 8. 保存JSON数据
        self.json_processor.save_json_data(json_data)
        
        print(f"✓ 项目 {item_name} 处理完成")
        logger.info(f"项目 {item_name} 处理完成")
        return json_data
    
    def query_item(self, item_name: str) -> Optional[Dict[str, Any]]:
        """查询项目信息
        
        Args:
            item_name: 项目名称
            
        Returns:
            Optional[Dict[str, Any]]: 项目信息
        """
        from config import DATA_OUTPUT_FILE
        import json
        
        # 检查数据文件是否存在
        if not os.path.exists(DATA_OUTPUT_FILE):
            print(f"✗ 数据文件不存在: {DATA_OUTPUT_FILE}")
            return None
        
        try:
            # 读取数据
            with open(DATA_OUTPUT_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 查找项目
            for item in data:
                name = item.get("name", "").split("】")[-1] if "name" in item else ""
                if name == item_name:
                    return item
            
            print(f"✗ 未找到项目: {item_name}")
            return None
        
        except Exception as e:
            print(f"✗ 查询出错: {e}")
            return None


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="药典定位系统 V6")
    parser.add_argument("--name", type=str, required=True, help="药品或检测方法名称")
    
    args = parser.parse_args()
    
    # 初始化系统
    system = PharmaScanAI()
    
    # 自动判断类型并处理
    system.process_item(args.name)


if __name__ == "__main__":
    main()