"""
PharmaScan AI (药典智析) - JSON处理模块
==================================

模块功能:
--------
该模块负责中国药典文本的分类和结构化处理，使用阿里云通义千问系列模型将OCR识别后的文本转换为结构化JSON数据。

主要功能:
1. 使用qwen-flash模型进行药品(drug)/检测方法(method)的文本分类
2. 使用qwen-plus模型将文本转换为结构化JSON数据
3. 将所有处理后的数据统一存储到data.json文件中

使用方法:
--------
1. 作为独立模块使用:
   ```
   python json_processor.py --name 维生素C
   python json_processor.py --name 枸橼酸西地那非
   ```
   
2. 作为库导入使用:
   ```python
   from json_processor import JsonProcessor
   from config import API_KEY
   
   # 初始化处理器
   processor = JsonProcessor(API_KEY)
   
   # 处理文本并保存
   json_data = processor.process_text_to_json("维生素C", "drug")
   processor.save_json_data(json_data)
   ```

重要类和函数:
-----------
- JsonProcessor: 核心处理类，负责文本分类和结构化处理
  - classify_content_type(): 判断文本是药品还是检测方法
  - process_text_to_json(): 将文本处理为结构化JSON
  - save_json_data(): 保存JSON数据到文件
  - get_existing_items(): 获取已存在的数据项

依赖项:
------
- Python 3.8+
- openai: 与阿里云通义千问API兼容的客户端
- 配置文件(config.py): 提供API密钥、日志配置和文件路径
- 文件结构:
  - TEXT_CORRECTED_DIR: 存放矫正后的文本文件
  - TEXT_EXTRACT_DIR: 存放原始提取的文本文件
  - DATA_OUTPUT_FILE: JSON数据输出文件路径
"""

import os
import json
import re
import argparse
from typing import Dict, Any, Optional, List
from openai import OpenAI

from config import logger, DATA_OUTPUT_FILE, TEXT_CORRECTED_DIR, TEXT_EXTRACT_DIR

class JsonProcessor:
    """JSON处理类 - 负责文本分类和结构化处理"""
    
    def __init__(self, api_key: str):
        """初始化JSON处理系统
        
        Args:
            api_key: OpenAI API密钥
        """
        logger.info("初始化JSON处理系统")
        try:
            self.ai_client = OpenAI(
                api_key=api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            logger.info("AI客户端初始化成功")
        except Exception as e:
            error_msg = f"AI客户端初始化失败: {e}"
            logger.error(error_msg)
            raise
            
        # 分类提示词 - 使用qwen-flash模型进行简单的drug/method分类
        self.classification_prompt = """
请判断以下文本内容是属于药品(drug)还是检测方法(method)，只需要返回"drug"或"method"，不要返回其他内容。

药品(drug)的特征：
- 通常包含【性状】、【检查】、【含量测定】、【规格】、【贮藏】等章节
- 可能包含药品名称、拼音、英文名、分子式等基本信息
- 描述的是具体的药物或药品

检测方法(method)的特征：
- 通常描述检测方法的原理、步骤、注意事项等
- 可能包含"指导原则"、"检测法"等关键词
- 描述的是一种方法、流程或标准

请根据以上特征，判断以下文本属于哪一类(返回"drug"或"method")：
"""
        
        # 统一的处理提示词，同时适用于drug和method
        self.unified_prompt = """
任务：
text2json，只需要生成返回json字符串给我，其他句子都不生成、不删减、不添加任何其他内容。
完成属于{{item_name}}的一个json结构，json格式如下：
[
    {
        "label": "自动判断是drug还是method，请根据文本内容自动判断是drug还是method，不需要额外说明判断过程",
        "name": "{{item_name}}",//对应文本中的项目名称
        "content":"......"//对应文本中的其余内容
    }
]
示例返回如下：
{"label": "drug","name": "枸橼酸西地那非","content": "Juyuansuan Xidinafei\\nSildenafil Citrate......"}
"""
            
    def clean_text(self, text: str) -> str:
        """清理文本，去除换行符、多余空格等非文本符号
        
        Args:
            text: 原始文本
            
        Returns:
            str: 清理后的文本
        """
        # 去除换行符、制表符等
        cleaned_text = re.sub(r'[\n\r\t]', ' ', text)
        # 去除多余空格
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
        # 去除简单空格（仅去除ASCII空格）
        cleaned_text = re.sub(r' ', '', cleaned_text)
        # 去除首尾空格
        cleaned_text = cleaned_text.strip()
        
        return cleaned_text
        


    def get_existing_items(self):
        """获取data.json中已存在的项目名列表"""
        existing_items = []
        if os.path.exists(DATA_OUTPUT_FILE):
            try:
                with open(DATA_OUTPUT_FILE, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        data = json.loads(content)
                        if isinstance(data, list):
                            for item in data:
                                if isinstance(item, dict) and "name" in item:
                                    existing_items.append(item["name"])
            except (json.JSONDecodeError, FileNotFoundError) as e:
                logger.warning(f"读取{DATA_OUTPUT_FILE}失败或文件格式不正确，将创建新文件: {e}")
        return existing_items
        
    def classify_content_type(self, text: str) -> str:
        """判断文本是药品还是检测方法
        
        Args:
            text: 需要分类的文本内容
            
        Returns:
            str: "drug"或"method"
        """
        logger.info("开始判断文本类型")
        
        try:
            # 使用qwen-flash模型进行分类
            completion = self.ai_client.chat.completions.create(
                model="qwen-flash",
                messages=[
                    {
                        "role": "system", 
                        "content": self.classification_prompt
                    },
                    {
                        "role": "user", 
                        "content": text
                    },
                ],
                extra_body={"enable_thinking": False},
            )
            
            # 获取模型返回的分类结果
            result = completion.choices[0].message.content.strip().lower()
            
            # 确保结果是"drug"或"method"
            if result == "drug" or result == "method":
                logger.info(f"文本类型判断结果: {result}")
                return result
            else:
                # 默认返回"drug"
                logger.warning(f"文本类型判断结果不明确: {result}，默认返回'drug'")
                return "drug"
                
        except Exception as e:
            logger.error(f"文本类型判断出错: {e}")
            # 出错时默认返回"drug"
            return "drug"
    
    def process_text_to_json(self, item_name: str, item_type: str = None) -> Optional[Dict[str, Any]]:
        """处理文本为JSON结构
        
        Args:
            item_name: 项目名称（药品名或方法名）
            item_type: 项目类型，"drug"或"method"，如果为None则自动判断
            
        Returns:
            Optional[Dict[str, Any]]: 处理后的JSON结构，失败则返回None
        """
        print(f"\n开始处理文本为JSON结构: {item_name}")
        logger.info(f"开始处理文本为JSON结构: {item_name}")
        
        # 首先检查是否有矫正后的文本
        corrected_file_path = os.path.join(TEXT_CORRECTED_DIR, f"{item_name}.txt")
        if os.path.exists(corrected_file_path):
            with open(corrected_file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            print(f"✓ 使用矫正后的文本: {corrected_file_path}")
            logger.info(f"使用矫正后的文本: {corrected_file_path}")
        else:
            # 如果没有矫正后的文本，使用提取的原始文本
            extract_file_path = os.path.join(TEXT_EXTRACT_DIR, f"{item_name}.txt")
            if os.path.exists(extract_file_path):
                with open(extract_file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                print(f"✓ 使用提取的原始文本: {extract_file_path}")
                logger.info(f"使用提取的原始文本: {extract_file_path}")
            else:
                error_msg = f"无法找到 {item_name} 的文本文件"
                print(f"✗ {error_msg}")
                logger.error(error_msg)
                return None
        
        # 检查文本是否为空或包含错误信息
        if not text or text.strip() == "" or "未能识别到有效文本内容" in text:
            error_msg = f"无法处理 {item_name} 的文本，因为OCR未能识别到有效内容"
            print(f"✗ {error_msg}")
            logger.error(error_msg)
            # 返回一个包含错误信息的JSON结构
            return {
                "error": True,
                "message": error_msg,
                "name": item_name,
                "type": item_type
            }
        
        # 使用统一的提示词模板，不再需要预先判断类型
        prompt_template = self.unified_prompt.replace("{{item_name}}", item_name)
        
        try:
            # 清理文本，去除换行符、空格等非文本符号
            cleaned_text = self.clean_text(text)
            logger.info("已清理文本，去除换行符、空格等非文本符号")
            
            # 使用qwen-flash模型处理文本
            completion = self.ai_client.chat.completions.create(
                model="qwen-flash",
                messages=[
                    {
                        "role": "system", 
                        "content": prompt_template
                    },
                    {
                        "role": "user", 
                        "content": cleaned_text
                    },
                ],
                extra_body={"enable_thinking": False},
            )
            
            # 获取模型返回的JSON字符串
            json_str = completion.choices[0].message.content.strip()
            
            # 提取JSON部分（可能包含```json和```标记）
            json_match = re.search(r'```json\n([\s\S]*?)\n```', json_str)
            if json_match:
                json_str = json_match.group(1)
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0].strip()
            
            # 检查JSON字符串是否为空
            if not json_str or json_str.strip() == "":
                raise ValueError("AI返回的JSON字符串为空")
            
            # 解析JSON
            try:
                if isinstance(json_str, str):
                    json_data = json.loads(json_str)
                else:
                    json_data = json_str
                
                # 如果是列表，取第一个元素
                if isinstance(json_data, list) and len(json_data) > 0:
                    json_data = json_data[0]
                
                print(f"✓ 成功处理文本为JSON结构: {item_name}")
                logger.info(f"成功处理文本为JSON结构: {item_name}")
                return json_data
            except json.JSONDecodeError as e:
                logger.error(f"JSON解析错误: {e}")
                logger.info("将使用原始文本内容")
                return json_str
        
        except Exception as e:
            print(f"✗ 处理文本为JSON结构时出错: {e}")
            logger.error(f"处理文本为JSON结构时出错: {e}")
            return None
    
    def save_json_data(self, json_data: Dict[str, Any]) -> bool:
        """保存JSON数据到文件
        
        Args:
            json_data: 需要保存的JSON数据
            
        Returns:
            bool: 保存成功返回True，否则返回False
        """
        print(f"\n开始保存JSON数据...")
        logger.info("开始保存JSON数据")
        
        try:
            # 确保输出目录存在
            os.makedirs(os.path.dirname(DATA_OUTPUT_FILE), exist_ok=True)
            
            # 读取现有数据（如果存在）
            existing_data = []
            if os.path.exists(DATA_OUTPUT_FILE):
                with open(DATA_OUTPUT_FILE, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        try:
                            existing_data = json.loads(content)
                        except json.JSONDecodeError:
                            logger.warning(f"{DATA_OUTPUT_FILE}格式不正确，将创建新文件")
                            existing_data = []
            
            # 检查json_data是否为字符串（JSON解析失败的情况）
            if isinstance(json_data, str):
                # 将字符串转换为简单的JSON对象
                processed_json_data = {
                    "name": "未知项目",
                    "content": json_data,
                    "error": "JSON解析失败，使用原始文本内容"
                }
                json_data = processed_json_data
                logger.warning("接收到字符串类型的JSON数据，已转换为对象格式")
            
            # 检查是否已存在相同名称的数据
            item_name = json_data.get("name", "").split("】")[-1] if "name" in json_data else ""
            
            for i, item in enumerate(existing_data):
                existing_name = item.get("name", "").split("】")[-1] if "name" in item else ""
                if existing_name == item_name:
                    # 更新现有数据
                    existing_data[i] = json_data
                    print(f"✓ 更新现有数据: {item_name}")
                    logger.info(f"更新现有数据: {item_name}")
                    break
            else:
                # 添加新数据
                existing_data.append(json_data)
                print(f"✓ 添加新数据: {item_name}")
                logger.info(f"添加新数据: {item_name}")
            
            # 保存数据
            with open(DATA_OUTPUT_FILE, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, ensure_ascii=False, indent=2)
            
            print(f"✓ JSON数据保存成功")
            logger.info("JSON数据保存成功")
            return True
            
        except Exception as e:
            print(f"✗ 保存JSON数据时出错: {e}")
            logger.error(f"保存JSON数据时出错: {e}")
            return False

def main():
    """命令行入口函数"""
    parser = argparse.ArgumentParser(description="PharmaScan AI - JSON处理模块")
    parser.add_argument("--name", type=str, required=True, help="药品或检测方法名称")
    
    args = parser.parse_args()
    
    # 获取API密钥
    from config import API_KEY
    api_key = API_KEY
    
    # 初始化处理器
    processor = JsonProcessor(api_key)
    
    # 处理文本
    json_data = processor.process_text_to_json(args.name)
    
    if json_data:
        # 保存JSON数据
        processor.save_json_data(json_data)
        
        # 打印结果
        print("\n处理结果:")
        print(json.dumps(json_data, ensure_ascii=False, indent=2))
    else:
        print(f"✗ 处理失败: {args.name}")

if __name__ == "__main__":
    main()