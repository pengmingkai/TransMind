#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能语音处理工具
支持三种不同时长音频的分类检测：
- 短音频（<3秒）
- 中音频（3-10秒）
- 长音频（>10秒）
"""

import os
import time
import librosa
import numpy as np
import json
from typing import Dict, Tuple, Optional
from transformers import (
    WhisperProcessor, 
    WhisperForConditionalGeneration,
    MarianTokenizer,
    MarianMTModel,
    pipeline
)
import torch

class AudioDurationDetector:
    """
    音频时长检测模块
    精确计算音频文件的播放时长
    """
    
    @staticmethod
    def get_audio_duration(audio_path: str) -> float:
        """
        计算音频文件的精确时长
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            float: 音频时长（秒）
            
        Raises:
            FileNotFoundError: 如果文件不存在
            Exception: 其他错误
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        try:
            # 使用librosa获取精确的音频时长
            # 对于不同格式的音频文件都能准确计算
            audio, sr = librosa.load(audio_path, sr=None)
            duration = len(audio) / sr
            return round(duration, 2)  # 保留两位小数
        except Exception as e:
            raise Exception(f"计算音频时长失败: {str(e)}")

class AudioClassifier:
    """
    音频分类模块
    根据时长阈值将音频准确归类为短、中、长三种类型
    """
    
    # 音频分类阈值（秒）
    SHORT_THRESHOLD = 3.0
    MEDIUM_THRESHOLD = 10.0
    
    # 音频类型常量
    AUDIO_TYPE_SHORT = "short"
    AUDIO_TYPE_MEDIUM = "medium"
    AUDIO_TYPE_LONG = "long"
    
    @classmethod
    def classify_audio(cls, duration: float) -> str:
        """
        根据音频时长分类
        
        Args:
            duration: 音频时长（秒）
            
        Returns:
            str: 音频类型 (short/medium/long)
        """
        if duration < cls.SHORT_THRESHOLD:
            return cls.AUDIO_TYPE_SHORT
        elif duration <= cls.MEDIUM_THRESHOLD:
            return cls.AUDIO_TYPE_MEDIUM
        else:
            return cls.AUDIO_TYPE_LONG
    
    @classmethod
    def get_audio_type_name(cls, audio_type: str) -> str:
        """
        获取音频类型的中文名称
        
        Args:
            audio_type: 音频类型
            
        Returns:
            str: 中文名称
        """
        type_names = {
            cls.AUDIO_TYPE_SHORT: "短音频",
            cls.AUDIO_TYPE_MEDIUM: "中音频",
            cls.AUDIO_TYPE_LONG: "长音频"
        }
        return type_names.get(audio_type, "未知类型")

class AudioProcessor:
    """
    音频处理模块
    针对不同类型音频的差异化检测处理流程
    """
    
    def __init__(self):
        # 初始化配置参数
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        # 不同音频类型的处理配置
        self.processing_config = {
            AudioClassifier.AUDIO_TYPE_SHORT: {
                "chunk_size": None,  # 短音频不分割
                "vad_threshold": 0.1,  # 更敏感的语音活动检测
                "batch_size": 1,
                "use_cache": True,
                "description": "短音频模式 - 适用于命令词、短语等，快速处理，低延迟"
            },
            AudioClassifier.AUDIO_TYPE_MEDIUM: {
                "chunk_size": None,  # 中音频一般也不分割
                "vad_threshold": 0.3,  # 标准语音活动检测
                "batch_size": 1,
                "use_cache": True,
                "description": "中音频模式 - 适用于句子、段落等，平衡速度和准确性"
            },
            AudioClassifier.AUDIO_TYPE_LONG: {
                "chunk_size": 30,  # 长音频分块处理，每块30秒
                "vad_threshold": 0.5,  # 较高的语音活动检测阈值
                "batch_size": 2,
                "use_cache": False,  # 长音频不使用缓存以节省内存
                "description": "长音频模式 - 适用于演讲、对话等，优化内存使用，保持准确性"
            }
        }
        
        # 模型实例缓存
        self.models = {}
    
    def get_processing_config(self, audio_type: str) -> Dict:
        """
        获取对应音频类型的处理配置
        
        Args:
            audio_type: 音频类型
            
        Returns:
            Dict: 处理配置参数
        """
        return self.processing_config.get(audio_type, self.processing_config[AudioClassifier.AUDIO_TYPE_MEDIUM])
    
    def process_audio_by_type(self, audio_path: str, audio_type: str) -> Dict:
        """
        根据音频类型进行差异化处理
        
        Args:
            audio_path: 音频文件路径
            audio_type: 音频类型
            
        Returns:
            Dict: 处理结果
        """
        config = self.get_processing_config(audio_type)
        
        # 记录处理开始时间
        start_time = time.time()
        
        # 根据不同音频类型选择处理策略
        processing_strategy = self._select_processing_strategy(audio_type)
        
        # 执行处理
        try:
            # 这里模拟处理过程，实际使用时应该调用真实的模型进行处理
            # 在实际应用中，这里会调用语音识别和翻译模型
            result = self._process_with_strategy(audio_path, audio_type, config)
            
            # 计算处理时间
            processing_time = round(time.time() - start_time, 2)
            
            # 构造完整结果
            return {
                "success": True,
                "audio_type": audio_type,
                "audio_type_name": AudioClassifier.get_audio_type_name(audio_type),
                "processing_strategy": processing_strategy,
                "processing_config": config["description"],
                "processing_time": processing_time,
                "result": result,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "audio_type": audio_type,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
    
    def _select_processing_strategy(self, audio_type: str) -> str:
        """
        根据音频类型选择处理策略
        
        Args:
            audio_type: 音频类型
            
        Returns:
            str: 处理策略描述
        """
        strategies = {
            AudioClassifier.AUDIO_TYPE_SHORT: "单步快速处理",
            AudioClassifier.AUDIO_TYPE_MEDIUM: "标准处理",
            AudioClassifier.AUDIO_TYPE_LONG: "分块优化处理"
        }
        return strategies.get(audio_type, "标准处理")
    
    def _process_with_strategy(self, audio_path: str, audio_type: str, config: Dict) -> Dict:
        """
        使用选定的策略处理音频
        注意：这里是模拟实现，实际应用中需要调用真实模型
        
        Args:
            audio_path: 音频文件路径
            audio_type: 音频类型
            config: 处理配置
            
        Returns:
            Dict: 处理结果
        """
        # 模拟不同类型音频的处理结果
        # 在实际应用中，这里会根据音频类型和配置调用不同的处理逻辑
        if audio_type == AudioClassifier.AUDIO_TYPE_LONG and config["chunk_size"]:
            # 模拟长音频分块处理
            duration = AudioDurationDetector.get_audio_duration(audio_path)
            chunks = int(np.ceil(duration / config["chunk_size"]))
            return {
                "transcription": "[模拟长音频转录结果]",
                "translation": "[模拟长音频翻译结果]",
                "chunk_processing": {
                    "total_chunks": chunks,
                    "chunk_size": config["chunk_size"]
                },
                "processing_details": {
                    "batch_size": config["batch_size"],
                    "used_cache": config["use_cache"],
                    "vad_threshold": config["vad_threshold"]
                }
            }
        else:
            # 短音频和中音频的处理
            return {
                "transcription": "[模拟音频转录结果]",
                "translation": "[模拟音频翻译结果]",
                "processing_details": {
                    "batch_size": config["batch_size"],
                    "used_cache": config["use_cache"],
                    "vad_threshold": config["vad_threshold"]
                }
            }

class SmartAudioProcessor:
    """
    智能音频处理主类
    整合音频检测、分类和处理功能
    """
    
    def __init__(self):
        self.detector = AudioDurationDetector()
        self.processor = AudioProcessor()
    
    def process_audio(self, audio_path: str) -> Dict:
        """
        完整的音频处理流程
        1. 检测音频时长
        2. 分类音频类型
        3. 根据类型进行差异化处理
        4. 返回统一格式的结果
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            Dict: 包含音频类型、时长信息和检测结果的完整处理结果
        """
        try:
            # 1. 检测音频时长
            duration = self.detector.get_audio_duration(audio_path)
            
            # 2. 分类音频类型
            audio_type = AudioClassifier.classify_audio(duration)
            
            # 3. 根据类型进行差异化处理
            process_result = self.processor.process_audio_by_type(audio_path, audio_type)
            
            # 4. 整合结果，添加时长信息
            final_result = {
                "audio_info": {
                    "file_path": audio_path,
                    "duration": duration,
                    "audio_type": audio_type,
                    "audio_type_name": AudioClassifier.get_audio_type_name(audio_type)
                },
                **process_result
            }
            
            return final_result
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "audio_info": {
                    "file_path": audio_path,
                    "duration": None,
                    "audio_type": None,
                    "audio_type_name": None
                },
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }

# 保持原有模型下载功能，但将其移至单独的函数
def download_models():
    """下载所需的语音识别和翻译模型"""
    print("开始下载语音转中文应用所需模型（轻量级版本）...")
    print("=" * 50)
    
    models = {}
    
    try:
        # 下载Whisper-tiny模型
        print("正在下载Whisper-tiny语音识别模型...")
        processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
        model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")
        models["whisper"] = {"processor": processor, "model": model}
        print("✓ Whisper-tiny模型下载完成（约151MB）")
        
        # 下载OPUS-MT en-zh模型
        print("正在下载OPUS-MT英语到中文翻译模型...")
        tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
        translation_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
        models["translator"] = {"tokenizer": tokenizer, "model": translation_model}
        print("✓ OPUS-MT en-zh模型下载完成（约200-300MB）")
        
        print("=" * 50)
        print("✅ 所有轻量级模型下载完成！")
        print("总模型大小：约350-450MB")
        print("模型已缓存到本地，可以在代码中直接使用")
        
        return models
        
    except Exception as e:
        print(f"❌ 模型下载失败: {e}")
        print("请检查网络连接后重试")
        return None

def main():
    """
    主函数
    演示音频处理流程
    """
    print("智能音频处理工具启动")
    print("支持三种音频类型：短音频(<3秒)、中音频(3-10秒)、长音频(>10秒)")
    print("=" * 50)
    
    # 创建智能音频处理器实例
    processor = SmartAudioProcessor()
    
    # 示例：处理测试音频文件
    test_file = "hello.mp3"
    if os.path.exists(test_file):
        print(f"处理测试音频文件: {test_file}")
        result = processor.process_audio(test_file)
        
        # 格式化输出结果
        print("\n处理结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"测试文件 {test_file} 不存在，请提供有效的音频文件路径")
        print("\n使用方法:")
        print("1. 确保音频文件存在")
        print("2. 调用SmartAudioProcessor类处理音频")
        print("3. 查看返回的处理结果")

if __name__ == "__main__":
    main()