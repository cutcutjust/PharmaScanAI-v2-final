"""
PharmaScan AI (药典智析) - PDF处理模块
==================================

主要功能:
--------
本模块负责从中国药典PDF文件中提取指定药品或方法的页面，并将其转换为高质量图像。
主要实现以下功能：
1. 根据药品/方法名称在目录中查找对应页码
2. 从PDF中提取对应页面为高分辨率图像
3. 保存图像到指定目录，并按药品/方法名称分类存储
4. 自动处理PDF页码与书本页码的偏移量

使用方法:
--------
1. 初始化PDF处理器:
   ```python
   from pdf_processor import PDFProcessor
   from config import CATALOG_FILE
   
   processor = PDFProcessor(catalog_path=CATALOG_FILE)
   ```

2. 提取药品/方法对应的PDF页面为图像:
   ```python
   images = processor.extract_pages_as_images(
       drug_name="枸橼酸西地那非",  # 药品/方法名称
       dpi=600  # 图像分辨率，默认600dpi
   )
   ```

3. 保存提取的图像到文件:
   ```python
   from config import OUTPUT_DIR
   
   saved_paths = processor.save_images(
       images=images,
       drug_name="枸橼酸西地那非",
       output_dir=OUTPUT_DIR
   )
   ```

重要类和函数:
-----------
- PDFProcessor: PDF处理主类
  - __init__(catalog_path): 初始化处理器，加载药典目录数据
  - search_drug_in_catalog(drug_name): 在目录中搜索药品/方法信息
  - calculate_pdf_page(book_page, part): 计算PDF实际页码索引
  - extract_pages_as_images(drug_name, output_format, dpi): 提取药品对应的PDF页面为图像
  - save_images(images, drug_name, output_dir): 保存提取的图像到文件

依赖项和兼容性:
------------
- 依赖库: 
  - PyMuPDF (fitz): PDF处理核心库
  - Pandas: 处理目录CSV数据
  - PIL (Pillow): 图像处理
  - NumPy: 数组处理
- 配置依赖: 
  - config.py中的PDF_FILES配置（包含药典PDF路径和页码偏移量）
  - 药典目录CSV文件（包含药品名称、部号和页码信息）
- 输入要求:
  - 药典PDF文件需按config.py中的路径配置存放
  - 目录CSV文件需包含"目录"、"部号"和"页号"列
- 输出格式: 
  - 默认输出为PIL Image对象
  - 保存为PNG格式（无损压缩，最高质量）
- 性能考虑:
  - 高DPI设置(600)会产生较大的图像文件
  - 处理大型PDF可能需要较多内存
"""

import fitz  # PyMuPDF
import pandas as pd
import os
from PIL import Image
import io
from typing import List, Dict, Optional, Tuple
from config import logger, PDF_FILES

class PDFProcessor:
    """PDF处理类，负责从PDF中提取页面"""
    
    def __init__(self, catalog_path: str):
        """初始化PDF处理器
        
        Args:
            catalog_path: 目录CSV文件路径
        """
        logger.info("初始化PDF处理系统")
        print("正在初始化PDF处理系统...")
        
        # 加载目录数据
        try:
            self.catalog_df = pd.read_csv(catalog_path, encoding='utf-8')
            print(f"✓ 成功加载 {len(self.catalog_df)} 条目录数据")
            logger.info(f"成功加载 {len(self.catalog_df)} 条目录数据")
        except Exception as e:
            error_msg = f"加载目录失败: {e}"
            print(f"✗ {error_msg}")
            logger.error(error_msg)
            raise
        
        # 验证PDF文件存在性
        for part_name, info in PDF_FILES.items():
            if os.path.exists(info["path"]):
                print(f"✓ {part_name}: 存在")
                logger.info(f"PDF文件验证: {part_name} 存在")
            else:
                error_msg = f"{part_name}: 不存在"
                print(f"✗ {error_msg}")
                logger.error(f"PDF文件验证: {error_msg}")
    
    def search_drug_in_catalog(self, drug_name: str) -> Optional[Dict]:
        """在目录中搜索药品信息
        
        Args:
            drug_name: 药品名称
            
        Returns:
            Optional[Dict]: 药品信息，包含drug_name, part, book_page, end_page
        """
        exact_match = self.catalog_df[self.catalog_df['目录'] == drug_name]
        if not exact_match.empty:
            result = exact_match.iloc[0]
            # 查找下一个药品的页码来确定结束页码
            part = result['部号']
            current_page = int(result['页号'])
            
            # 在相同部号中查找下一个药品
            same_part_items = self.catalog_df[self.catalog_df['部号'] == part]
            next_items = same_part_items[same_part_items['页号'] > current_page].sort_values('页号')
            
            # 如果找到下一个药品，则结束页码为下一个药品的页码减1
            if not next_items.empty:
                next_page = int(next_items.iloc[0]['页号'])
                end_page = next_page
            else:
                # 如果没有下一个药品，则假设结束页码为当前页码+3（默认最多4页）
                end_page = current_page + 3
            
            drug_info = {
                "drug_name": result['目录'],
                "part": part,
                "book_page": current_page,
                "end_page": end_page
            }
            print(f"✓ 精确匹配找到: {drug_info}")
            return drug_info
        
        # 模糊匹配
        print("精确匹配未找到，尝试模糊匹配...")
        fuzzy_matches = self.catalog_df[self.catalog_df['目录'].str.contains(drug_name, na=False, regex=False)]
        
        if not fuzzy_matches.empty:
            print(f"找到 {len(fuzzy_matches)} 个模糊匹配:")
            for idx, row in fuzzy_matches.iterrows():
                print(f"  - {row['目录']} (书本页码:{row['页号']}, {row['部号']})")
            
            result = fuzzy_matches.iloc[0]
            part = result['部号']
            current_page = int(result['页号'])
            
            # 在相同部号中查找下一个药品
            same_part_items = self.catalog_df[self.catalog_df['部号'] == part]
            next_items = same_part_items[same_part_items['页号'] > current_page].sort_values('页号')
            
            # 如果找到下一个药品，则结束页码为下一个药品的页码
            if not next_items.empty:
                next_page = int(next_items.iloc[0]['页号'])
                end_page = next_page
            else:
                # 如果没有下一个药品，则假设结束页码为当前页码+3（默认最多4页）
                end_page = current_page + 3
                
            drug_info = {
                "drug_name": result['目录'],
                "part": part, 
                "book_page": current_page,
                "end_page": end_page
            }
            print(f"✓ 使用第一个模糊匹配结果: {drug_info}")
            return drug_info
        
        print(f"✗ 未在目录中找到: {drug_name}")
        return None
    
    def calculate_pdf_page(self, book_page: int, part: str) -> int:
        """计算PDF实际页码索引
        
        Args:
            book_page: 书本页码
            part: 药典部号
            
        Returns:
            int: PDF页码索引
        """
        if part in PDF_FILES:
            pdf_book_offset = PDF_FILES[part]["pdf_book_offset"]
            pdf_page = book_page + pdf_book_offset
            pdf_page_index = pdf_page - 1
            print(f"书本页码 {book_page} + PDF偏移量 {pdf_book_offset} = PDF页码 {pdf_page}（索引 {pdf_page_index}）")
            return pdf_page_index
        else:
            print(f"✗ 未知的药典部号: {part}")
            return book_page - 1
    
    def extract_pages_as_images(self, drug_name: str, 
                              output_format: str = "PIL",
                              dpi: int = 600) -> Optional[List[Image.Image]]:
        """提取药品对应的PDF页面为图片
        
        Args:
            drug_name: 药品名称
            output_format: 输出格式 ("PIL", "numpy", "base64")
            dpi: 图片分辨率，默认600dpi以确保最高质量和文字清晰度
            
        Returns:
            Optional[List[Image.Image]]: 提取的图像列表
        """
        print(f"\n开始提取药品 '{drug_name}' 的PDF页面图片...")
        
        # 搜索药品信息
        drug_info = self.search_drug_in_catalog(drug_name)
        if not drug_info:
            return None
        
        # 计算起始和结束PDF页码索引
        start_pdf_page_index = self.calculate_pdf_page(drug_info["book_page"], drug_info["part"])
        end_pdf_page_index = self.calculate_pdf_page(drug_info["end_page"], drug_info["part"])
        
        # 获取PDF文件路径
        pdf_path = PDF_FILES[drug_info["part"]]["path"]
        if not os.path.exists(pdf_path):
            print(f"✗ PDF文件不存在: {pdf_path}")
            return None
        
        try:
            # 打开PDF文件
            print(f"正在打开PDF文件: {pdf_path}")
            pdf_document = fitz.open(pdf_path)
            total_pages = len(pdf_document)
            print(f"PDF总页数: {total_pages}")
            
            # 提取从起始页到结束页的所有页面
            pages_to_extract = list(range(start_pdf_page_index, end_pdf_page_index + 1))
            print(f"将提取从第 {start_pdf_page_index + 1} 页到第 {end_pdf_page_index + 1} 页，共 {len(pages_to_extract)} 页")
            extracted_images = []
            
            for i, page_index in enumerate(pages_to_extract):
                if page_index < total_pages:
                    print(f"正在提取第 {page_index + 1} 页 (索引 {page_index})...")
                    
                    page = pdf_document.load_page(page_index)
                    zoom = dpi / 72.0
                    matrix = fitz.Matrix(zoom, zoom)
                    pix = page.get_pixmap(matrix=matrix)
                    
                    # 转换为PIL Image
                    img_data = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_data))
                    extracted_images.append(img)
                    print(f"✓ 页面 {page_index + 1} 提取完成 (PIL格式)")
                else:
                    print(f"⚠ 页面 {page_index + 1} 超出PDF范围，跳过")
                    break
            
            pdf_document.close()
            print(f"✓ 成功提取 {len(extracted_images)} 页图片")
            return extracted_images
            
        except Exception as e:
            error_msg = f"提取PDF页面出错: {e}"
            print(f"✗ {error_msg}")
            logger.error(error_msg)
            return None
    
    def save_images(self, images: List[Image.Image], drug_name: str, output_dir: str) -> List[str]:
        """保存提取的图像到文件
        
        Args:
            images: 图像列表
            drug_name: 药品名称
            output_dir: 输出目录
            
        Returns:
            List[str]: 保存的图像文件路径列表
        """
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取药品信息
        drug_info = self.search_drug_in_catalog(drug_name)
        if not drug_info:
            print(f"⚠ 无法获取药品 '{drug_name}' 的部码和页码信息，使用默认命名")
            part_code = "未知部"
            book_page = 0
        else:
            # 从部号中提取部码（如"中国药典2025年版二部" -> "2"）
            part_code = drug_info["part"].split("部")[0][-1]
            book_page = drug_info["book_page"]
        
        # 清理文件名中的特殊字符
        safe_drug_name = "".join(c for c in drug_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
        
        # 创建药品专属子文件夹
        drug_dir = os.path.join(output_dir, safe_drug_name)
        os.makedirs(drug_dir, exist_ok=True)
        print(f"✓ 创建药品专属文件夹: {drug_dir}")
        
        # 保存图像
        saved_paths = []
        for i, img in enumerate(images):
            # 添加部码和页码到文件名
            page_num = book_page + i
            
            # 构建输出文件名
            output_filename = f"{safe_drug_name}_部{part_code}_页{page_num}.png"
            output_path = os.path.join(drug_dir, output_filename)
            
            # 使用最高质量参数保存PNG图片
            img.save(output_path, "PNG", optimize=True, compress_level=0)
            saved_paths.append(output_path)
            print(f"✓ 高质量图片已保存: {output_path}")
        
        return saved_paths