"""
文本矫正处理器模块 (Text Correction Processor)

此模块提供了文本矫正处理功能，用于处理从PDF提取的药典文本内容，进行矫正和规范化。
通过AI技术和PubChem数据库集成，实现药品信息的自动化校正和标准化。

主要功能：
1. 英文名称提取与矫正 - 使用AI模型从中文药品描述中提取和校正英文名称
2. 化学信息矫正 - 结合PubChem数据库验证和更新分子式、分子量等化学信息
3. 文本格式规范化 - 保持原始文本结构的同时修正化学信息错误
4. 批量处理支持 - 可处理单个药品或批量处理多个药品条目

重要类和方法：
- TextCorrectionProcessor - 主处理类，提供文本矫正的核心功能
  - process_item() - 处理单个药品条目的主方法
  - _correct_english_name() - 提取并矫正药品英文名称
  - _correct_chemical_info() - 矫正化学信息
  - _query_pubchem() - 查询PubChem数据库获取标准化的化学信息

使用方法:
    1. 作为模块导入：
       ```python
       from textCorrection_processor import TextCorrectionProcessor
       processor = TextCorrectionProcessor()
       corrected_text = processor.process_item("枸橼酸西地那非")
       ```
       
    2. 作为独立脚本运行：
       ```bash
       python textCorrection_processor.py --item 枸橼酸西地那非
       python textCorrection_processor.py --item 维生素C
       ```

依赖项和兼容性要求：
- Python 3.8+
- 外部库: openai, pubchempy, pandas
- 配置文件: 需要config.py中的API_KEY和相关路径配置
- 数据要求: 需要预先提取的文本文件位于TEXT_EXTRACT_DIR目录
- 网络要求: 需要互联网连接以访问OpenAI API和PubChem数据库
"""

import os
import re
import json
import time
import argparse
import pandas as pd
from typing import List, Tuple, Dict, Any, Optional
from openai import OpenAI
import pubchempy as pcp
from pubchempy import ServerBusyError, TimeoutError, NotFoundError

# 导入配置
from config import (
    logger, API_KEY, CATALOG_FILE, TEXT_DIR, 
    DATA_DIR, TEXT_EXTRACT_DIR, TEXT_CORRECTED_DIR
)

class TextCorrectionProcessor:
    """文本矫正处理器类
    
    用于处理从PDF提取的文本内容，进行矫正和规范化。
    主要功能包括英文名称提取与矫正、化学信息矫正等。
    """
    
    def __init__(self, api_key: str = API_KEY):
        """初始化文本矫正处理器
        
        Args:
            api_key: OpenAI API密钥，默认使用config中的API_KEY
        """
        logger.info("初始化文本矫正处理器")
        self.api_key = api_key
        self.client = self._init_ai_client()
        
    def _init_ai_client(self) -> Optional[OpenAI]:
        """初始化AI客户端
        
        Returns:
            Optional[OpenAI]: 初始化后的AI客户端，如果失败则返回None
        """
        try:
            client = OpenAI(
                api_key=self.api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            logger.info("AI客户端初始化成功")
            return client
        except Exception as e:
            logger.error(f"AI客户端初始化失败: {e}")
            return None
    
    def process_item(self, item_name: str) -> str:
        """处理单个药品或方法
        
        Args:
            item_name: 药品或方法名称
            
        Returns:
            str: 矫正后的文本
        """
        try:
            logger.info(f"开始处理: {item_name}")
            
            # 获取已提取的文本内容
            extracted_content = self._get_extracted_content(item_name)
            
            if not extracted_content:
                logger.error(f"无法获取{item_name}的提取文本内容，处理终止")
                return ""
            
            # 矫正英文名称
            item_name, english_name, content_with_english = self._correct_english_name(item_name, extracted_content)
            
            # 矫正化学信息
            item_name, english_name, corrected_content = self._correct_chemical_info(item_name, english_name, content_with_english)
            
            # 保存修正后的文本
            self._save_corrected_text(item_name, corrected_content)
            
            logger.info(f"处理完成: {item_name}")
            return corrected_content
            
        except Exception as e:
            logger.error(f"处理失败: {item_name}, 错误: {e}", exc_info=True)
            return ""
    
    def _get_extracted_content(self, item_name: str) -> str:
        """获取已提取的文本内容
        
        Args:
            item_name: 药品或方法名称
            
        Returns:
            str: 提取的文本内容
        """
        try:
            logger.info(f"开始获取{item_name}的已提取文本内容")
            
            # 构建提取文本文件路径
            extract_file_path = os.path.join(TEXT_EXTRACT_DIR, f"{item_name}.txt")
            
            # 检查文件是否存在
            if os.path.exists(extract_file_path):
                # 读取文件内容
                with open(extract_file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                logger.info(f"成功从{extract_file_path}读取已提取的文本内容")
                return content
            else:
                # 如果文件不存在，记录警告并返回空字符串
                logger.warning(f"未找到{item_name}的已提取文本文件: {extract_file_path}")
                return ""
                
        except Exception as e:
            logger.error(f"获取已提取文本内容失败: {e}", exc_info=True)
            return ""
    
    def _save_corrected_text(self, item_name: str, corrected_text: str) -> str:
        """保存修正后的文本到text_corrected目录
        
        Args:
            item_name: 药品或方法名称
            corrected_text: 修正后的文本内容
            
        Returns:
            str: 保存的文件路径
        """
        try:
            # 确保目录存在
            os.makedirs(TEXT_CORRECTED_DIR, exist_ok=True)
            
            # 构建文件路径
            file_path = os.path.join(TEXT_CORRECTED_DIR, f"{item_name}.txt")
            
            # 保存文件
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(corrected_text)
                
            logger.info(f"已保存修正后的文本到: {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"保存修正后文本失败: {e}", exc_info=True)
            return ""
    
    def _correct_english_name(self, item_name: str, content: str) -> Tuple[str, str, str]:
        """
        AI提取并矫正药品英文名
        
        Args:
            item_name: 药品中文名
            content: 药品正文内容
            
        Returns:
            Tuple[str, str, str]: (药品中文名, 修正后的英文名, 修正后的正文)
        """
        try:
            logger.info(f"开始提取并矫正药品英文名: {item_name}")
            
            if not self.client:
                logger.error("AI客户端未初始化")
                return item_name, "", content
            
            # 使用AI模型从文本中提取并矫正英文名
            logger.debug("准备AI模型提取英文名...")
            prompt = f"""
请从以下药品正文内容中提取并矫正药品的英文名称：

药品中文名：{item_name}
正文内容：{content}

任务要求：
1. 从正文内容中识别出药品的英文名称
2. 根据药品的中文名称，确保英文名称的准确性
3. 如果发现英文名称有错误（如OCR识别错误、拼写错误等），请进行矫正
4. 如果正文中没有英文名称，请根据中文名称提供标准的英文名称

请只返回最终的正确英文名称，不要包含其他内容。如果无法确定英文名称，请返回"UNKNOWN"。

英文名称："""

            logger.debug(f"发送AI请求，提示词长度: {len(prompt)}")
            response = self.client.chat.completions.create(
                model="qwen-flash",
                messages=[
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                temperature=0.1,
                max_tokens=150
            )
            
            extracted_english_name = response.choices[0].message.content.strip()
            logger.debug(f"AI返回的英文名: {extracted_english_name}")
            
            # 检查是否成功提取到英文名
            if extracted_english_name == "UNKNOWN" or not extracted_english_name:
                logger.info(f"AI未能从{item_name}中提取到英文名")
                return item_name, "", content
            
            # 直接使用AI提取的英文名，不进行正则匹配
            logger.info(f"AI成功提取英文名: {extracted_english_name}")
            
            # 打印完整正文内容
            print(f"\n===== 英文名矫正阶段完整正文 ({item_name}) =====")
            print(content)  # 打印原始内容，不进行替换
            print("=" * 50)
            
            # 记录完整正文到日志
            logger.info(f"英文名矫正阶段完整正文 ({item_name}):\n{content}")
            
            return item_name, extracted_english_name, content
            
        except Exception as e:
             logger.error(f"AI提取英文名失败: {e}", exc_info=True)
             return item_name, "", content
    
    def _query_pubchem(self, english_name: str) -> Optional[Dict[str, Any]]:
        """
        查询PubChem数据库
        
        Args:
            english_name: 药品英文名
            
        Returns:
            Optional[Dict[str, Any]]: PubChem查询结果
        """
        try:
            logger.info(f"开始查询PubChem数据库: {english_name}")
            logger.debug(f"使用名称搜索: {english_name}")
            
            compounds = self._retry_pubchem_request(pcp.get_compounds, english_name, 'name')
            
            if compounds:
                compound = compounds[0]
                logger.info(f"PubChem查询成功: 找到{len(compounds)}个结果，使用第一个结果(CID={compound.cid})")
                logger.debug(f"化合物信息: 分子式={compound.molecular_formula}, 分子量={compound.molecular_weight}")
                logger.info(f"""化合物信息: 
                    分子式={compound.molecular_formula}, 
                    分子量={compound.molecular_weight}, 
                    英文名称={compound.iupac_name},
                    SMILES={compound.smiles},
                    InChI={compound.inchi}
                """)
                print(f"""化合物信息: 
                    分子式={compound.molecular_formula}, 
                    分子量={compound.molecular_weight}, 
                    英文名称={compound.iupac_name},
                    SMILES={compound.smiles},
                    InChI={compound.inchi}
                """)
                return {
                    'cid': compound.cid,
                    'molecular_formula': compound.molecular_formula,
                    'molecular_weight': compound.molecular_weight,
                    'iupac_name': compound.iupac_name,
                    'smiles': compound.smiles,
                    'inchi': compound.inchi
                }
            else:
                logger.warning(f"PubChem查询未找到结果: {english_name}")
                return None
                
        except Exception as e:
            logger.error(f"PubChem查询失败: {e}", exc_info=True)
            return None
    
    def _retry_pubchem_request(self, func, *args, max_retries=3, retry_delay=2, timeout=30, **kwargs):
        """
        执行PubChem API请求，并在遇到服务器繁忙错误时自动重试
        
        Args:
            func: 要执行的PubChem函数
            *args: 传递给函数的位置参数
            max_retries: 最大重试次数
            retry_delay: 重试间隔时间(秒)
            timeout: 请求超时时间(秒)
            **kwargs: 传递给函数的关键字参数
            
        Returns:
            函数执行结果
        """
        # 如果kwargs中没有指定timeout，则添加默认值
        if 'timeout' not in kwargs:
            kwargs['timeout'] = timeout
        
        logger.debug(f"执行PubChem请求: 函数={func.__name__}, 参数={args}, 超时={timeout}秒")
            
        retries = 0
        while retries <= max_retries:
            try:
                logger.debug(f"PubChem请求尝试 #{retries+1}/{max_retries+1}")
                result = func(*args, **kwargs)
                logger.debug(f"PubChem请求成功完成")
                return result
            except ServerBusyError as e:
                retries += 1
                if retries > max_retries:
                    logger.error(f"达到最大重试次数({max_retries})，请求失败: {e}")
                    raise
                logger.warning(f"服务器繁忙，{retry_delay}秒后进行第{retries}次重试...")
                time.sleep(retry_delay)
                # 每次重试增加等待时间，避免频繁请求
                retry_delay *= 1.5
            except TimeoutError as e:
                logger.error(f"请求超时: {e}")
                raise
            except NotFoundError as e:
                logger.error(f"未找到请求的资源: {e}")
                raise
            except Exception as e:
                logger.error(f"发生未预期的错误: {e}", exc_info=True)
                raise
    
    def _ai_correct_chemical_info(self, item_name: str, english_name: str, 
                                content: str, pubchem_info: Dict[str, Any]) -> str:
        """
        使用AI模型修正化学信息
        
        Args:
            item_name: 药品中文名
            english_name: 药品英文名
            content: 原始正文内容
            pubchem_info: PubChem查询结果
            
        Returns:
            str: 修正后的正文内容
        """
        try:
            if not self.client:
                logger.error("AI客户端未初始化")
                return content
            
            prompt = f"""
请根据PubChem数据库的准确信息，修正以下药品正文中的化学信息：

药品中文名：{item_name}
药品英文名：{english_name}

PubChem数据库信息：
{pubchem_info}

原始正文：
{content}

请修正正文中的以下化学信息（如果存在错误），只修正化学信息，其他内容保持不变：
1. 分子式
2. 分子量
3. 化学名称
4. 其他化学相关信息

保持正文的原始格式和结构，只修正错误的化学信息。
如果原文中的化学信息已经正确，请保持不变。
仅返回修正后的正文，不包含任何额外的解释或注释。
修正后的正文："""

            response = self.client.chat.completions.create(
                model="qwen-flash",
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=2000
            )
            
            corrected_content = response.choices[0].message.content.strip()
            
            logger.info(f"化学信息修正完成: {item_name}")
            
            return corrected_content
            
        except Exception as e:
            logger.error(f"AI修正化学信息失败: {e}")
            return content
    
    def _correct_chemical_info(self, item_name: str, english_name: str, content: str) -> Tuple[str, str, str]:
        """
        AI矫正化学信息
        
        Args:
            item_name: 药品中文名
            english_name: 药品英文名
            content: 药品正文内容
            
        Returns:
            Tuple[str, str, str]: (药品中文名, 英文名, 修正后的正文)
        """
        try:
            logger.info(f"开始矫正化学信息: {item_name} ({english_name})")
            
            if not english_name or english_name == "UNKNOWN":
                logger.warning(f"药品{item_name}没有有效英文名，跳过化学信息修正")
                return item_name, english_name, content
            
            # 查询PubChem数据库
            logger.debug(f"开始查询PubChem数据库: {english_name}")
            pubchem_info = self._query_pubchem(english_name)
            
            if not pubchem_info:
                logger.warning(f"未在PubChem中找到{english_name}的信息")
                return item_name, english_name, content
            
            logger.debug(f"成功获取PubChem信息: CID={pubchem_info.get('cid')}, 分子式={pubchem_info.get('molecular_formula')}")
            
            # 使用AI模型修正化学信息
            logger.debug("开始使用AI模型修正化学信息...")
            corrected_content = self._ai_correct_chemical_info(
                item_name, english_name, content, pubchem_info
            )
            
            logger.info(f"化学信息修正完成: {item_name}")
            
            # 打印完整正文内容
            print(f"\n===== 化学信息矫正阶段完整正文 ({item_name}) =====")
            print(corrected_content)
            print("=" * 50)
            
            # 记录完整正文到日志
            logger.info(f"化学信息矫正阶段完整正文 ({item_name}):\n{corrected_content}")
            
            return item_name, english_name, corrected_content
            
        except Exception as e:
            logger.error(f"AI矫正化学信息失败: {e}", exc_info=True)
            return item_name, english_name, content


# 以下是独立脚本功能，保留原有功能
def load_catalog_data():
    """加载药典目录数据
    
    Returns:
        pd.DataFrame: 目录数据
    """
    try:
        catalog_data = pd.read_csv(CATALOG_FILE)
        logger.info(f"成功加载目录数据，共{len(catalog_data)}条记录")
        return catalog_data
    except Exception as e:
        logger.error(f"加载目录数据失败: {e}")
        return pd.DataFrame(columns=["目录", "部", "页码"])


def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='PharmaScan AI - 文本矫正处理工具')
    parser.add_argument('--item', type=str, required=True, help='要处理的单个药品或方法名称')
    args = parser.parse_args()
    
    # 初始化文本矫正处理器
    processor = TextCorrectionProcessor()
    
    # 处理单个药品或方法
    logger.info(f"开始处理单个药品或方法: {args.item}")
    result = processor.process_item(args.item)
    if result:
        logger.info(f"成功处理: {args.item}")
        print(f"成功处理: {args.item}")
    else:
        logger.error(f"处理失败: {args.item}")
        print(f"处理失败: {args.item}")

if __name__ == "__main__":
    main()
