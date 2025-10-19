"""
PharmaScan AI (药典智析) - 配置模块
存储所有常量和配置信息
"""

import os
import logging
import datetime
import sys
import io

# 解决中文乱码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 使用os.path获取当前文件的绝对路径，然后获取其所在目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 默认数据目录
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
# Pharmacopoeia目录
PHARMACOPOEIA_DIR = os.path.join(PROJECT_ROOT, 'Pharmacopoeia')
# 目录文件
CATALOG_FILE = os.path.join(PHARMACOPOEIA_DIR, '中国药典2025年版1-4部目录.csv')
# 药典PDF文件
PDF_PART1_FILE = os.path.join(PHARMACOPOEIA_DIR, '药典1.pdf')
PDF_PART2_FILE = os.path.join(PHARMACOPOEIA_DIR, '药典2.pdf')
PDF_PART3_FILE = os.path.join(PHARMACOPOEIA_DIR, '药典3.pdf')
PDF_PART4_FILE = os.path.join(PHARMACOPOEIA_DIR, '药典4.pdf')

# 输出路径
OUTPUT_DIR = os.path.join(DATA_DIR, "image")
SPLIT_DIR = os.path.join(DATA_DIR, "image_split")  # 切分图像的输出目录
TEXT_DIR = os.path.join(DATA_DIR, 'text')
TEXT_EXTRACT_DIR = os.path.join(DATA_DIR, 'text_extracted')
TEXT_CORRECTED_DIR = os.path.join(DATA_DIR, 'text_corrected')  # 修正后的文本保存目录
DATA_OUTPUT_FILE = os.path.join(DATA_DIR, 'data.json')  # 统一数据输出文件
LOG_DIR = os.path.join(PROJECT_ROOT, 'logs')  # 日志目录

# 支持的图片格式
SUPPORTED_IMAGE_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']

# API配置
API_KEY = "这里填上你自己的API密钥"

# PDF文件配置
PDF_FILES = {
    "中国药典2025年版一部": {
        "path": PDF_PART1_FILE,
        "pdf_book_offset": 48  # 一部药典PDF页码与书本页码的偏移量
    },
    "中国药典2025年版二部": {
        "path": PDF_PART2_FILE,
        "pdf_book_offset": 50  # 二部药典PDF页码与书本页码的偏移量
    },
    "中国药典2025年版三部": {
        "path": PDF_PART3_FILE, 
        "pdf_book_offset": 34  # 三部药典PDF页码与书本页码的偏移量
    },
    "中国药典2025年版四部": {
        "path": PDF_PART4_FILE,
        "pdf_book_offset": 40  # 四部药典PDF页码与书本页码的偏移量
    }
}

# 确保必要目录存在
for dir_path in [OUTPUT_DIR, SPLIT_DIR, TEXT_DIR, DATA_DIR, LOG_DIR, PHARMACOPOEIA_DIR, TEXT_EXTRACT_DIR, TEXT_CORRECTED_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 配置日志记录
def setup_logger():
    """配置并返回日志记录器"""
    log_file = os.path.join(LOG_DIR, f"pharmacopoeia_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("PharmacopoeiaPositioning")

# 创建日志记录器
logger = setup_logger()