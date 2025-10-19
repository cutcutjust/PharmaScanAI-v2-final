"""
PharmaScan AI (药典智析) - 单项提取处理模块
负责从OCR文本中提取特定药品或方法的内容

主要功能:
1. 从data\\text目录读取OCR文本文件
2. 使用AI模型(qwen-flash)提取特定药品或方法的内容
3. 将提取的内容保存到data\\text_extracted目录

使用方法:
1. 命令行使用:
   python Extract_processor.py --item 枸橼酸西地那非
   python Extract_processor.py --item 维生素C

2. 在Python代码中导入使用:
   ```python
   from Extract_processor import ExtractProcessor
   
   # 初始化提取处理器
   processor = ExtractProcessor()
   
   # 提取内容
   processor.extract_item_content("维生素C")
   ```

重要类和函数:
- ExtractProcessor: 提取处理器类，用于与main.py集成
  - extract_item_content(): 提取指定药品或方法的内容
  - _extract_item_content_with_ai(): 使用AI模型提取内容
  - _extract_item_content_fallback(): 传统方法提取内容(备选)

依赖:
- Python 3.8+
- pandas: 用于读取和处理目录数据
- openai: 用于调用AI模型
- logging: 用于日志记录

兼容性:
- 与PharmaScanAI v2.0+兼容
- 需要配置OpenAI API密钥(通义千问)
"""

import os
import re
import json
import logging
import argparse
import pandas as pd
from typing import List, Tuple, Dict, Any, Optional
from openai import OpenAI
from config import API_KEY, TEXT_DIR, TEXT_EXTRACT_DIR, CATALOG_FILE, logger

class ExtractProcessor:
    """提取处理器类，用于从OCR文本中提取特定药品或方法的内容"""
    
    def __init__(self, api_key: str = None):
        """初始化提取处理器
        
        Args:
            api_key: OpenAI API密钥，如果为None则使用config.py中的API_KEY
        """
        # 使用传入的API密钥或从config.py获取
        self.api_key = api_key if api_key else API_KEY
        
        # 使用config.py中的logger或创建新的logger
        if logger:
            self.logger = logger
        else:
            # 设置日志
            self.logger = logging.getLogger("ExtractProcessor")
            self.logger.setLevel(logging.INFO)
            if not self.logger.handlers:
                handler = logging.StreamHandler()
                formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
                handler.setFormatter(formatter)
                self.logger.addHandler(handler)
            
        # 设置路径，使用config.py中的配置
        self.text_dir = TEXT_DIR
        self.output_dir = TEXT_EXTRACT_DIR
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 加载目录数据
        try:
            self.catalog_data = pd.read_csv(CATALOG_FILE)
            self.logger.info(f"成功加载目录数据，共{len(self.catalog_data)}条记录")
        except Exception as e:
            self.logger.error(f"加载目录数据失败: {e}")
            self.catalog_data = pd.DataFrame(columns=["目录", "部", "页码"])
            
        # 初始化AI客户端
        try:
            self.ai_client = OpenAI(
                api_key=self.api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            self.logger.info("AI客户端初始化成功")
        except Exception as e:
            self.logger.error(f"AI客户端初始化失败: {e}")
            raise
            
    def read_text_files(self, item_name: str) -> List[Tuple[str, str]]:
        """读取指定药品目录下的文本文件
        
        Args:
            item_name: 药品或方法名称
            
        Returns:
            List[Tuple[str, str]]: 文件名和内容的列表
        """
        # 构建药品特定的文本目录路径
        item_text_dir = os.path.join(self.text_dir, item_name)
        self.logger.info(f"开始读取{item_text_dir}目录下的文本文件")
        
        # 检查总目录是否存在
        if not os.path.exists(self.text_dir):
            self.logger.error(f"文本总目录{self.text_dir}不存在")
            return []
            
        # 检查药品特定目录是否存在
        if not os.path.exists(item_text_dir):
            self.logger.warning(f"药品目录{item_text_dir}不存在，尝试在总目录中查找")
            # 如果药品特定目录不存在，尝试在总目录中查找
            return self._read_files_from_dir(self.text_dir, item_name)
            
        # 从药品特定目录读取文件
        return self._read_files_from_dir(item_text_dir)
        
    def _read_files_from_dir(self, directory: str, name_filter: str = None) -> List[Tuple[str, str]]:
        """从指定目录读取文本文件
        
        Args:
            directory: 目录路径
            name_filter: 文件名过滤条件（可选）
            
        Returns:
            List[Tuple[str, str]]: 文件名和内容的列表
        """
        text_files = []
        try:
            for filename in os.listdir(directory):
                # 如果有过滤条件，检查文件名是否包含过滤条件
                if name_filter and name_filter not in filename:
                    continue
                    
                if filename.endswith(".txt"):
                    file_path = os.path.join(directory, filename)
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            content = f.read()
                        text_files.append((filename, content))
                        self.logger.info(f"成功读取文件{filename}，字符数: {len(content)}")
                    except Exception as e:
                        self.logger.error(f"读取文件{filename}失败: {e}")
        except Exception as e:
            self.logger.error(f"读取目录{directory}失败: {e}")
                    
        self.logger.info(f"共读取{len(text_files)}个文本文件")
        return text_files
        
    def _clean_text(self, text: str) -> str:
        """清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            str: 清理后的文本
        """
        # 移除多余的空白字符
        cleaned_text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符
        cleaned_text = re.sub(r'[^\w\s\u4e00-\u9fff.,;:()[\]{}《》""''、，。；：（）【】「」『』！？]', '', cleaned_text)
        return cleaned_text
        
    def extract_item_content(self, item_name: str = None) -> str:
        """
        提取指定药品或方法的内容
        
        Args:
            item_name: 药品或方法名称，如果为None则使用默认值"枸橼酸西地那非"
            
        Returns:
            str: 提取的内容，如果提取失败则返回None
        """
        if item_name is None:
            item_name = "枸橼酸西地那非"
            
        self.logger.info(f"开始提取{item_name}的内容")
        
        # 读取文本文件，传入药品名称
        text_files = self.read_text_files(item_name)
        if not text_files:
            self.logger.error("未找到任何文本文件")
            return None
            
        # 合并所有文本
        all_text = "\n".join([file_content for _, file_content in text_files])
        
        # 清理文本
        cleaned_text = self._clean_text(all_text)
        
        # 使用AI提取内容
        extracted_content = self._extract_item_content_with_ai(item_name, cleaned_text)
        
        if not extracted_content:
            self.logger.error(f"未能提取到{item_name}的内容")
            return None
            
        # 保存提取的内容
        self._save_extracted_content(item_name, extracted_content)
        self.logger.info(f"{item_name}的内容提取完成")
        
        return extracted_content
    
    def _extract_item_content_with_ai(self, item_name: str, text: str) -> str:
        """
        使用AI模型提取特定药品或方法的内容，能够精确区分相似药品名（如"枸橼酸西地那非"和"枸橼酸西地那非片"）
        
        Args:
            item_name: 药品或方法名称
            text: 清理后的文本
            
        Returns:
            str: 提取的相关内容
        """
        try:
            self.logger.info(f"使用AI模型提取{item_name}的内容")
            
            # 初始化变量
            
            # 获取下一个药品名称
            item_name_next = None
            current_index = None
            
            # 在目录中查找当前药品的索引
            for idx, row in self.catalog_data.iterrows():
                if row['目录'] == item_name:
                    current_index = idx
                    break
                    
            # 如果找到当前药品的索引，尝试获取下一个药品
            if current_index is not None and current_index + 1 < len(self.catalog_data):
                item_name_next = self.catalog_data.iloc[current_index + 1]['目录']
            
            # 准备更精确的提示词，包含相似药品名的信息
            prompt = f"""
请从以下OCR文本中精确提取关于"{item_name}"的完整内容。这是一个非常重要的任务，请确保：

1. 只提取"{item_name}"的内容，绝对不要包含其他药品或方法的内容，
提取的内容应该一直到下一个药品或方法条目"{item_name_next if item_name_next else ''}"的开始（不包含下一个药品或方法条目）
2. 提取的内容必须从"{item_name}"的标题开始，即开头是"{item_name}"
3. 如果文本中存在表格，请尽量保持表格的格式
文本是用paddleOCR按行识别出来的，表格数据会乱,需要你帮我还原实际的表格形式,
例如：
时间（分钟)
流动相A（%）
流动相B（%）
100
100
25
100
100
30
100
31
100
38
还原后的表格数据形式是：
时间（分钟）	流动相A（%）	流动相B（%）
100	100	25
100	100	30
100	100	31
100	100	38
4. 请纠正OCR可能产生的错误，特别是药品名称的错误，一些处于图片边缘的文本，可能被分成两半，导致ocr识别错误，需要推断出个别错漏的字。
5. 返回纯文本格式，不包含任何Markdown或HTML标签
6. 生成的内容根据语义进行分行，分段，便于读者阅读，不要只写在同一行
"""

            prompt += f"\nOCR文本内容：\n{text}"
            
            # 调用AI模型
            completion = self.ai_client.chat.completions.create(
                model="qwen-flash",  # 使用速度快、成本低的模型
                messages=[
                    {
                        "role": "system", 
                        "content": "你是一个专业的药典内容提取助手，擅长从OCR文本中精确提取特定药品或方法的内容，能够区分相似名称的药品或方法。你的任务是精确提取指定药品的内容，不多不少。"
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    },
                ]
            )
            
            # 获取模型返回的结果
            extracted_content = completion.choices[0].message.content.strip()
            
            if not extracted_content:
                self.logger.warning(f"AI模型未能提取到{item_name}的内容")
                # 如果AI提取失败，尝试使用传统方法提取
                self.logger.info(f"尝试使用传统方法提取{item_name}内容")
                return self._extract_item_content_fallback(item_name, text)
            
            # 验证提取的内容是否包含药品名
            if item_name not in extracted_content:
                self.logger.warning(f"AI提取的内容可能不准确，未包含药品名{item_name}")
                # 直接使用传统方法提取，不再尝试二次AI提取
                return self._extract_item_content_fallback(item_name, text)
            
            self.logger.info(f"AI模型成功提取{item_name}的内容，字符数: {len(extracted_content)}")
            return extracted_content
            
        except Exception as e:
            self.logger.error(f"使用AI提取{item_name}内容失败: {e}", exc_info=True)
            # 如果AI提取失败，尝试使用传统方法提取
            self.logger.info(f"尝试使用传统方法提取{item_name}内容")
            return self._extract_item_content_fallback(item_name, text)
    
    def _extract_item_content_fallback(self, item_name: str, text: str) -> str:
        """
        使用传统方法提取内容（作为AI方法的备选）
        
        Args:
            item_name: 药品或方法名称
            text: 清理后的文本
            
        Returns:
            str: 提取的相关内容
        """
        self.logger.info(f"使用传统方法提取{item_name}的内容")
        
        # 查找药品名称的位置
        start_pos = text.find(item_name)
        if start_pos == -1:
            self.logger.error(f"未找到{item_name}在文本中的位置")
            return ""
            
        # 从药品名称开始提取内容
        content_from_start = text[start_pos:]
        
        # 查找下一个药品的位置
        next_item = None
        current_index = None
        
        # 在目录中查找当前药品的索引
        for idx, row in self.catalog_data.iterrows():
            if row['目录'] == item_name:
                current_index = idx
                break
                
        # 如果找到当前药品的索引，尝试获取下一个药品
        if current_index is not None and current_index + 1 < len(self.catalog_data):
            next_item = self.catalog_data.iloc[current_index + 1]['目录']
            
        # 如果找到下一个药品，使用它作为结束标记
        end_pos = -1
        if next_item:
            end_pos = content_from_start.find(next_item)
            
        # 提取内容
        if end_pos != -1:
            extracted_content = content_from_start[:end_pos].strip()
        else:
            # 如果没有找到下一个药品，提取所有剩余内容
            extracted_content = content_from_start.strip()
            
        return extracted_content
            

    
    def _save_extracted_content(self, item_name: str, content: str):
        """
        保存提取的内容到文件
        
        Args:
            item_name: 药品或方法名称
            content: 提取的内容
        """
        # 创建文件名
        filename = f"{item_name}.txt"
        file_path = os.path.join(self.output_dir, filename)
        
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
            self.logger.info(f"成功保存{item_name}的内容到{file_path}")
        except Exception as e:
            self.logger.error(f"保存{item_name}的内容失败: {e}")


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="提取特定药品或方法的内容")
    parser.add_argument("--item", type=str, help="要提取的药品或方法名称")
    return parser.parse_args()


if __name__ == "__main__":
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    # 解析命令行参数
    args = parse_arguments()
    
    try:
        # 尝试导入配置
        from config import API_KEY as CONFIG_API_KEY, TEXT_DIR, OUTPUT_DIR, CATALOG_FILE, logger as config_logger
        api_key = CONFIG_API_KEY
        logger = config_logger
        # 创建提取处理器
        processor = ExtractProcessor()
    except ImportError:
        # 如果无法导入配置，使用独立模式
        logger.info("未找到配置文件，使用独立模式运行")
        api_key = API_KEY
        if not api_key:
            logger.error("未设置API密钥")
            exit(1)
        # 创建独立提取处理器
        processor = ExtractProcessorStandalone(api_key)
    
    # 提取内容
    if args.item:
        result = processor.extract_item_content(args.item)
    else:
        # 默认提取"枸橼酸西地那非"的内容
        result = processor.extract_item_content()
        
    if result:
        logger.info(f"内容提取成功，长度: {len(result)}")
    else:
        logger.error("内容提取失败")