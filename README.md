# PharmaScan AI (药典智析)
## *Intelligent Pharmacopoeia Information Extraction System (智能药典信息提取系统)*

作者：J
时间：2025年10月19日

PharmaScan AI (药典智析) 是一个基于AI的2025版中国药典内容提取和结构化处理系统，能够从药典PDF文件中精确定位、提取和结构化药品信息和检测方法。

## 项目概述

本系统实现了从药典PDF文件中提取、处理和结构化药品信息的完整流程，主要功能包括：

1. **PDF页面提取与定位** - 根据药品名称定位并提取相关页面
2. **图像处理与分割** - 将PDF页面转换为图像并进行优化处理
3. **OCR文字识别** - 从图像中提取文字内容
4. **内容提取处理** - 从OCR文本中提取完整药品或方法内容
5. **文本矫正处理** - 使用AI技术矫正OCR识别错误，包括英文名称和化学信息矫正
6. **AI文本结构化** - 将矫正后的文本转换为结构化JSON数据
7. **数据查询功能** - 支持对已处理药品的信息进行查询

## 系统架构

系统由以下核心模块组成：

- **主程序模块** (`main.py`) - 整合所有功能模块，提供命令行接口
- **配置模块** (`config.py`) - 存储所有常量和配置信息
- **PDF处理模块** (`pdf_processor.py`) - 负责从PDF中提取页面为图片
- **图像处理模块** (`image_processor.py`) - 负责图像切分和处理
- **OCR处理模块** (`ocr_processor.py`) - 负责图像文字识别
- **内容提取模块** (`Extract_processor.py`) - 负责从OCR文本中提取完整药品或方法内容
- **文本矫正模块** (`textCorrection_processor.py`) - 负责OCR文本矫正，包括英文名称和化学信息矫正
- **JSON处理模块** (`json_processor.py`) - 负责将矫正后的文本转换为结构化JSON数据

## 目录结构

```
PharmaScan AI/
├─data                                # 数据目录
│  ├─data.json                        # 结构化数据输出
│  ├─image                            # 提取的原始图像
│  │  └─枸橼酸西地那非                # 按药品名称组织
│  ├─image_split                      # 切分后的图像
│  │  └─枸橼酸西地那非                # 按药品名称组织
│  ├─text                             # OCR识别文本
│  │  └─枸橼酸西地那非                # 按药品名称组织
│  ├─text_corrected                   # 矫正后的文本
│  │  └─枸橼酸西地那非                # 按药品名称组织
│  └─text_extracted                   # 提取后的文本
│     └─枸橼酸西地那非                # 按药品名称组织
├─Pharmacopoeia                       # 药典数据目录
│  ├─药典1.pdf                        # 中国药典2025年版 一部 PDF
│  ├─药典2.pdf                        # 中国药典2025年版 二部 PDF
│  ├─药典3.pdf                        # 中国药典2025年版 三部 PDF
│  ├─药典4.pdf                        # 中国药典2025年版 四部 PDF
│  └─中国药典2025年版1-4部目录.csv    # 药典目录文件
│  └─中国药典2025年版1-4部目录.csv    # 药典目录文件
├─config.py                           # 配置文件
├─main.py                             # 主程序入口
├─pdf_processor.py                    # PDF处理模块
├─image_processor.py                  # 图像处理模块
├─ocr_processor.py                    # OCR处理模块
├─Extract_processor.py                # 内容提取模块
├─textCorrection_processor.py         # 文本矫正模块
├─json_processor.py                   # JSON处理模块
├─README.md                           # 项目说明文档
└─requirements.txt                    # 项目依赖项
```

## 核心功能

### 1. PDF页面提取与定位

- 根据药品名称在目录中查找对应页码
- 支持精确匹配和模糊匹配
- 计算PDF实际页码并提取为高质量图像

### 2. 图像处理与分割

- 将PDF页面转换为高分辨率图像
- 自动将页面切分为左右两列，便于OCR处理
- 支持中文路径和文件名

### 3. OCR文字识别

- 使用PaddleOCR进行中文文字识别
- 针对模糊图像的高级预处理
- 支持文本方向分类和识别

### 4. 内容提取处理

- 使用AI技术(qwen-flash)从OCR文本中精确提取药品或方法的完整内容
- 支持多页文本的智能合并
- 支持精确区分相似药品名称（如"枸橼酸西地那非"和"枸橼酸西地那非片"）

### 5. 文本矫正处理

- 使用AI技术矫正OCR识别中的错误
- 通用文本预处理，清理和标准化文本格式
- AI英文名称矫正，基于qwen-flash模型纠正药品英文名称
- AI化学信息矫正，结合PubChem数据库验证和矫正化学信息

### 6. AI文本结构化

- 使用阿里云通义千问系列模型处理中国药典文本
- 自动分类药品(drug)和检测方法(method)
- 将矫正后的文本转换为结构化JSON数据
- 处理表格数据、分子式等特殊内容

### 7. 数据查询功能

- 支持查询已处理的药品和检测方法信息
- 返回结构化的JSON数据

## 使用方法

### 命令行使用

本系统可通过命令行方式使用，支持以下参数：

- `--name`: 指定要处理的药品或检测方法名称（必需）

#### 示例

1. 处理药品或检测方法（自动识别类型）：
   ```
   python main.py --name 枸橼酸西地那非
   python main.py --name 维生素C
   python main.py --name 熔点测定法
   ```

### 在Python代码中使用

```python
from main import PharmaScanAI

# 初始化系统
system = PharmaScanAI()

# 处理项目（自动判断类型）
result = system.process_item("阿莫西林")
result = system.process_item("熔点测定法")

# 查询已处理项目
result = system.query_item("阿莫西林")
```

## 系统要求

### 依赖项

主要依赖项包括：

- **paddleocr**: 3.2.0 - 用于OCR文字识别
- **paddlepaddle**: 3.2.0 - PaddlePaddle深度学习框架
- **pymupdf**: 1.26.4 - PDF处理
- **opencv-python**: 4.12.0.88 - 图像处理
- **openai**: 1.109.1 - 与阿里云通义千问API兼容的客户端
- **scikit-image**: 0.25.2 - 高级图像处理
- **pubchempy**: 1.0.4 - 用于化学信息矫正

详见`requirements.txt`

## QuickStart 安装指南

1. 下载本项目，切换到项目根目录即可

2. 创建并激活虚拟环境（推荐）
   ```
   conda create -n pharmaScanAI python=3.10
   conda activate pharmaScanAI
   ```

3. 安装依赖项
   ```
   pip install -r requirements.txt
   ```

4. 配置API密钥
   - 在`config.py`中设置您的API密钥（阿里云百炼平台）

5. 准备药典文件
   - 将药典PDF文件放置在`Pharmacopoeia/`目录下
   - 确保目录文件`中国药典2025年版1-4部目录.csv`存在

6. 运行示例
   ```
   python main.py --name 枸橼酸西地那非
   ```

## 开发者信息

本系统使用Python开发，采用模块化设计，便于扩展和维护。
主要技术栈包括：

- PaddleOCR用于文字识别
- PyMuPDF用于PDF处理
- OpenCV用于图像处理
- 阿里云通义千问系列模型用于文本分类和结构化

PharmaScan AI (药典智析) v2-final版本
2025年10月19日