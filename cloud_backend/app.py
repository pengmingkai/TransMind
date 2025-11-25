import os
import time
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import librosa
import soundfile as sf
import numpy as np
from transformers import pipeline, AutoModelForSpeechSeq2Seq, AutoProcessor
import torch
import sys
# 添加项目根目录到Python路径，以便导入自定义模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from download_models import AudioClassifier

# 加载环境变量
load_dotenv()

# 配置日志
logging.basicConfig(level=os.getenv('LOG_LEVEL', 'INFO'))
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

class SpeechTranslationService:
    def __init__(self):
        self.whisper_model = None
        self.translation_pipeline = None
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.models_loaded = False
        
        # 性能统计和负载监控
        self.benchmark_results = {
            'speech_recognition_speed': None,  # 语音识别速度（秒/秒音频）
            'translation_speed': None,        # 翻译速度（秒/字符）
            'total_processing_speed': None   # 总处理速度（秒/秒音频）
        }
        self.real_time_stats = {
            'current_queue_size': 0,         # 当前排队任务数
            'last_30s_processed_audio_duration': 0,  # 最近30秒处理的音频总时长
            'last_30s_processed_text_length': 0,     # 最近30秒处理的文本总长度
            'last_30s_speech_recognition_time': 0,  # 最近30秒语音识别总时间
            'last_30s_translation_time': 0,        # 最近30秒翻译总时间
            'last_update_time': time.time(),        # 上次统计更新时间
            'real_time_speech_speed': None,         # 实时语音识别速度
            'real_time_translation_speed': None     # 实时翻译速度
        }
        
        # 不同音频类型的处理配置
        self.audio_type_config = {
            self.AudioClassifier.AUDIO_TYPE_SHORT: {
                'chunk_length_s': 30,
                'max_new_tokens': 1024,
                'return_timestamps': False,
                'description': '标准处理模式'
            },
            self.AudioClassifier.AUDIO_TYPE_MEDIUM: {
                'chunk_length_s': 30,
                'max_new_tokens': 1024,
                'return_timestamps': False,
                'description': '标准处理模式'
            },
            self.AudioClassifier.AUDIO_TYPE_LONG: {
                'chunk_length_s': 30,
                'max_new_tokens': 2048,
                'return_timestamps': True,
                'description': '长音频优化模式'
            }
        }
        
        # 启动时预加载模型
        self.load_models()
        # 启动时运行基准测试
        self.run_benchmark()
    
    def load_models(self):
        """加载语音识别和翻译模型"""
        try:
            logger.info("开始预加载语音识别模型...")
            
            # 加载Whisper模型
            whisper_path = os.getenv('WHISPER_MODEL_PATH')
            if not os.path.exists(whisper_path):
                logger.error(f"Whisper模型路径不存在: {whisper_path}")
                raise FileNotFoundError(f"Whisper模型路径不存在: {whisper_path}")
                
            self.whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
                whisper_path, torch_dtype=self.torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
            )
            self.whisper_model.to(self.device)
            
            self.processor = AutoProcessor.from_pretrained(whisper_path)
            
            logger.info("开始预加载翻译模型...")
            
            # 加载翻译模型
            translation_path = os.getenv('TRANSLATION_MODEL_PATH')
            if not os.path.exists(translation_path):
                logger.error(f"翻译模型路径不存在: {translation_path}")
                raise FileNotFoundError(f"翻译模型路径不存在: {translation_path}")
                
            self.translation_pipeline = pipeline(
                "translation",
                model=translation_path,
                src_lang="eng_Latn",
                tgt_lang="zho_Hans",
                device=0 if torch.cuda.is_available() else -1
            )
            
            self.models_loaded = True
            logger.info("模型预加载完成，服务已就绪")
            
        except Exception as e:
            logger.error(f"模型预加载失败: {e}")
            self.models_loaded = False
            raise
    
    def speech_to_text(self, audio_path):
        """语音转文本"""
        try:
            # 读取音频文件
            audio_input, sample_rate = librosa.load(audio_path, sr=16000)
            
            # 处理音频
            inputs = self.processor(audio_input, sampling_rate=sample_rate, return_tensors="pt")
            
            # 移动到设备
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 生成文本
            with torch.no_grad():
                generated_ids = self.whisper_model.generate(**inputs)
            
            # 解码结果
            transcription = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            return transcription
            
        except Exception as e:
            logger.error(f"语音识别失败: {e}")
            raise
    
    def translate_text(self, text):
        """翻译文本"""
        try:
            if not text or text.strip() == "":
                return ""
            
            # 使用翻译管道
            result = self.translation_pipeline(text)
            return result[0]['translation_text']
            
        except Exception as e:
            logger.error(f"翻译失败: {e}")
            raise
    
    def run_benchmark(self):
        """运行基准测试，使用hello.mp3测试处理速度"""
        if not self.models_loaded:
            logger.warning("模型未加载，跳过基准测试")
            return
            
        benchmark_file = "hello.mp3"
        if not os.path.exists(benchmark_file):
            logger.warning(f"基准测试文件 {benchmark_file} 不存在，跳过基准测试")
            return
            
        try:
            logger.info("开始运行基准测试...")
            
            # 获取音频时长
            audio_duration = librosa.get_duration(filename=benchmark_file)
            logger.info(f"基准测试音频时长: {audio_duration:.2f}秒")
            
            # 测试语音识别速度
            logger.info("测试语音识别速度...")
            speech_start = time.time()
            english_text = self.speech_to_text(benchmark_file)
            speech_time = time.time() - speech_start
            
            # 计算语音识别速度（秒/秒音频）
            speech_speed = speech_time / audio_duration
            self.benchmark_results['speech_recognition_speed'] = speech_speed
            logger.info(f"语音识别速度: {speech_speed:.3f} 秒/秒音频")
            
            # 测试翻译速度
            logger.info("测试翻译速度...")
            if english_text and len(english_text) > 0:
                translation_start = time.time()
                chinese_text = self.translate_text(english_text)
                translation_time = time.time() - translation_start
                
                # 计算翻译速度（秒/字符）
                char_count = len(english_text)
                translation_speed = translation_time / char_count if char_count > 0 else 0
                self.benchmark_results['translation_speed'] = translation_speed
                logger.info(f"翻译速度: {translation_speed:.4f} 秒/字符")
            
            # 测试总处理速度
            logger.info("测试总处理速度...")
            total_start = time.time()
            result = self.speech_to_chinese(benchmark_file)
            total_time = time.time() - total_start
            
            if result['success']:
                total_speed = total_time / audio_duration
                self.benchmark_results['total_processing_speed'] = total_speed
                logger.info(f"总处理速度: {total_speed:.3f} 秒/秒音频")
            
            logger.info("基准测试完成")
            logger.info(f"基准测试结果: {self.benchmark_results}")
            
        except Exception as e:
            logger.error(f"基准测试失败: {e}")
    
    def get_audio_duration(self, audio_path):
        """获取音频文件时长"""
        try:
            import librosa
            audio_array, sampling_rate = librosa.load(audio_path, sr=None)
            duration = len(audio_array) / sampling_rate
            return duration
        except Exception as e:
            logger.error(f"获取音频时长失败: {e}")
            return 10.0  # 默认时长10秒
    
    def update_real_time_stats(self):
        """更新实时性能统计"""
        current_time = time.time()
        
        # 如果超过30秒，重置统计
        if current_time - self.real_time_stats['last_update_time'] > 30:
            # 计算实时速度
            if self.real_time_stats['last_30s_processed_audio_duration'] > 0:
                self.real_time_stats['real_time_speech_speed'] = (
                    self.real_time_stats['last_30s_speech_recognition_time'] / 
                    self.real_time_stats['last_30s_processed_audio_duration']
                )
            if self.real_time_stats['last_30s_processed_text_length'] > 0:
                self.real_time_stats['real_time_translation_speed'] = (
                    self.real_time_stats['last_30s_translation_time'] / 
                    self.real_time_stats['last_30s_processed_text_length']
                )
            
            # 重置30秒统计
            self.real_time_stats['last_30s_processed_audio_duration'] = 0
            self.real_time_stats['last_30s_processed_text_length'] = 0
            self.real_time_stats['last_30s_speech_recognition_time'] = 0
            self.real_time_stats['last_30s_translation_time'] = 0
            self.real_time_stats['last_update_time'] = current_time
    
    def calculate_estimated_wait_time(self):
        """计算预计等待时间"""
        # 使用基准测试的平均处理时间作为每个任务的平均处理时间
        avg_processing_time_per_task = self.benchmark_results.get('total_processing_speed', 1.0) * 10  # 假设平均音频时长10秒
        
        # 计算预计等待时间 = 平均处理时间 × 排队数量
        estimated_wait_time = avg_processing_time_per_task * self.real_time_stats['current_queue_size']
        
        return round(estimated_wait_time, 2)
    
    # 音频类型配置
    class AudioClassifier:
        AUDIO_TYPE_SHORT = 1  # 短音频 (<=10秒)
        AUDIO_TYPE_MEDIUM = 2  # 中音频 (10-30秒)
        AUDIO_TYPE_LONG = 3   # 长音频 (>30秒)
        
        @classmethod
        def classify_audio(cls, duration):
            if duration <= 10:
                return cls.AUDIO_TYPE_SHORT
            elif duration <= 30:
                return cls.AUDIO_TYPE_MEDIUM
            else:
                return cls.AUDIO_TYPE_LONG
        
        @classmethod
        def get_audio_type_name(cls, audio_type):
            type_names = {
                cls.AUDIO_TYPE_SHORT: "短音频",
                cls.AUDIO_TYPE_MEDIUM: "中音频",
                cls.AUDIO_TYPE_LONG: "长音频"
            }
            return type_names.get(audio_type, "未知类型")
    

    
    def speech_to_chinese(self, audio_path):
        """将语音转换为中文，支持根据音频类型进行差异化处理"""
        start_time = time.time()
        
        # 增加队列大小
        self.real_time_stats['current_queue_size'] += 1
        
        try:
            # 检查文件大小和音频时长限制
            max_duration = int(os.getenv('MAX_AUDIO_DURATION', 30))
            duration = self.get_audio_duration(audio_path)
            
            if duration > max_duration:
                return {
                    "success": False,
                    "error": f'音频时长超过限制，最大支持{max_duration}秒',
                    "duration": duration,
                    "processing_time": round(time.time() - start_time, 2)
                }
            
            # 分类音频类型
            audio_type = self.AudioClassifier.classify_audio(duration)
            audio_type_name = self.AudioClassifier.get_audio_type_name(audio_type)
            
            logger.info(f"处理{audio_type_name}，时长：{duration:.2f}秒")
            
            # 获取对应音频类型的处理配置
            config = self.audio_type_config.get(audio_type, self.audio_type_config[self.AudioClassifier.AUDIO_TYPE_MEDIUM])
            
            # 根据音频类型选择处理策略
            result = self._process_audio_by_type(audio_path, audio_type, config, duration)
            
            # 添加音频类型信息
            if 'audio_info' not in result:
                result['audio_info'] = {}
            
            result['audio_info'].update({
                'audio_type': audio_type,
                'audio_type_name': audio_type_name,
                'processing_config': config['description']
            })
            
            # 保留原有返回格式兼容性
            if result['success']:
                result["english_text"] = result.get("transcription", "")
                result["chinese_text"] = result.get("translation", "")
                result["processing_time"] = round(result["processing_time"]["total"], 2)
            
            return result
            
        except Exception as e:
            logger.error(f"语音转中文处理失败: {e}")
            return {
                "success": False,
                "error": str(e),
                "processing_time": round(time.time() - start_time, 2),
                "audio_info": {
                    "audio_type": None,
                    "audio_type_name": None
                }
            }
        finally:
            # 减少队列大小
            self.real_time_stats['current_queue_size'] = max(0, self.real_time_stats['current_queue_size'] - 1)
    
    def _process_audio_by_type(self, audio_path, audio_type, config, duration):
        """根据音频类型进行差异化处理"""
        try:
            # 语音识别 - 根据音频类型使用不同参数
            speech_start = time.time()
            
            # 对于长音频，使用分块处理
            if audio_type == self.AudioClassifier.AUDIO_TYPE_LONG:
                english_text = self._process_long_audio(audio_path, config)
            else:
                # 短音频和中音频标准处理
                english_text = self.speech_to_text(audio_path)
            
            speech_time = time.time() - speech_start
            
            # 文本翻译
            translation_start = time.time()
            chinese_text = self.translate_text(english_text)
            translation_time = time.time() - translation_start
            
            # 总处理时间
            total_time = speech_time + translation_time
            
            # 更新实时统计
            self.real_time_stats['last_30s_processed_audio_duration'] += duration
            self.real_time_stats['last_30s_processed_text_length'] += len(english_text)
            self.real_time_stats['last_30s_speech_recognition_time'] += speech_time
            self.real_time_stats['last_30s_translation_time'] += translation_time
            
            return {
                'success': True,
                'transcription': english_text,
                'translation': chinese_text,
                'processing_time': {
                    'speech_recognition': speech_time,
                    'translation': translation_time,
                    'total': total_time
                },
                'audio_info': {
                    'duration': duration
                }
            }
            
        except Exception as e:
            logger.error(f"根据音频类型处理失败: {e}")
            raise
    
    def _process_long_audio(self, audio_path, config):
        """长音频优化处理"""
        logger.info(f"开始长音频优化处理，配置: {config}")
        
        try:
            # 读取音频文件
            audio_input, sample_rate = librosa.load(audio_path, sr=16000)
            
            # 设置处理参数
            chunk_length_s = config.get('chunk_length_s', 30)
            chunk_size = chunk_length_s * sample_rate
            
            # 分块处理
            chunks = []
            for i in range(0, len(audio_input), chunk_size):
                chunk = audio_input[i:i + chunk_size]
                
                # 处理当前块
                inputs = self.processor(chunk, sampling_rate=sample_rate, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # 使用配置的参数
                with torch.no_grad():
                    generated_ids = self.whisper_model.generate(
                        **inputs,
                        max_new_tokens=config.get('max_new_tokens', 1024),
                        return_timestamps=config.get('return_timestamps', False)
                    )
                
                # 解码结果
                chunk_transcription = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                chunks.append(chunk_transcription)
            
            # 合并结果
            full_transcription = ' '.join(chunks)
            logger.info(f"长音频处理完成，生成{len(full_transcription)}个字符")
            
            return full_transcription
            
        except Exception as e:
            logger.error(f"长音频处理失败: {e}")
            # 失败时回退到标准处理
            return self.speech_to_text(audio_path)

# 初始化服务
service = SpeechTranslationService()

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    # 更新实时性能统计
    service.update_real_time_stats()
    
    # 计算预计等待时间
    estimated_wait_time = service.calculate_estimated_wait_time()
    
    return jsonify({
        "status": "healthy",
        "models_loaded": service.models_loaded,
        "device": service.device,
        "benchmark_results": service.benchmark_results,
        "real_time_stats": {
            "estimated_wait_time": estimated_wait_time,  # 预计等待时间（秒）
            "current_queue_size": service.real_time_stats['current_queue_size'],  # 保留排队数量用于调试
            "real_time_speech_speed": service.real_time_stats['real_time_speech_speed'],
            "real_time_translation_speed": service.real_time_stats['real_time_translation_speed']
        },
        "message": "模型已预加载，服务就绪" if service.models_loaded else "模型加载失败，服务不可用"
    })

@app.route('/speech-to-chinese', methods=['POST'])
def speech_to_chinese_endpoint():
    """语音转中文接口"""
    # 记录请求接收时间
    request_received_time = time.time()
    
    try:
        # 检查文件
        if 'audio' not in request.files:
            return jsonify({"success": False, "error": "未提供音频文件"}), 400
        
        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({"success": False, "error": "未选择文件"}), 400
        
        # 保存临时文件
        temp_dir = os.getenv("TEMP_DIR", "temp")
        temp_path = os.path.join(temp_dir, f"temp_{int(time.time())}_{audio_file.filename}")
        os.makedirs(temp_dir, exist_ok=True)
        audio_file.save(temp_path)
        
        try:
            # 处理音频
            result = service.speech_to_chinese(temp_path)
            
            # 记录处理完成时间
            processing_completed_time = time.time()
            
            # 添加服务器处理时间信息
            result["server_processing_metrics"] = {
                "request_received_time": request_received_time,
                "processing_completed_time": processing_completed_time,
                "server_processing_time": processing_completed_time - request_received_time
            }
            
            return jsonify(result)
            
        finally:
            # 清理临时文件
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
    except Exception as e:
        logger.error(f"接口处理失败: {e}")
        
        # 记录错误发生时间
        error_time = time.time()
        
        return jsonify({
            "success": False, 
            "error": str(e),
            "server_processing_metrics": {
                "request_received_time": request_received_time,
                "processing_completed_time": error_time,
                "server_processing_time": error_time - request_received_time
            }
        }), 500

@app.route('/translate', methods=['POST'])
def translate_endpoint():
    """翻译接口"""
    # 记录请求接收时间
    request_received_time = time.time()
    
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"success": False, "error": "未提供文本"}), 400
        
        text = data['text'].strip()
        if not text:
            return jsonify({"success": False, "error": "文本为空"}), 400
        
        start_time = time.time()
        
        try:
            chinese_text = service.translate_text(text)
            processing_time = time.time() - start_time
            
            # 记录处理完成时间
            processing_completed_time = time.time()
            
            return jsonify({
                "success": True,
                "original_text": text,
                "translated_text": chinese_text,
                "processing_time": round(processing_time, 2),
                "server_processing_metrics": {
                    "request_received_time": request_received_time,
                    "processing_completed_time": processing_completed_time,
                    "server_processing_time": processing_completed_time - request_received_time
                }
            })
            
        except Exception as e:
            # 记录错误发生时间
            error_time = time.time()
            
            return jsonify({
                "success": False,
                "error": str(e),
                "processing_time": round(time.time() - start_time, 2),
                "server_processing_metrics": {
                    "request_received_time": request_received_time,
                    "processing_completed_time": error_time,
                    "server_processing_time": error_time - request_received_time
                }
            }), 500
            
    except Exception as e:
        logger.error(f"翻译接口失败: {e}")
        
        # 记录错误发生时间
        error_time = time.time()
        
        return jsonify({
            "success": False, 
            "error": str(e),
            "server_processing_metrics": {
                "request_received_time": request_received_time,
                "processing_completed_time": error_time,
                "server_processing_time": error_time - request_received_time
            }
        }), 500

@app.route('/process-audio-file', methods=['POST'])
def process_audio_file_endpoint():
    """本地音频文件处理接口"""
    # 记录请求接收时间
    request_received_time = time.time()
    
    try:
        # 检查文件
        if 'audio_file' not in request.files:
            return jsonify({"success": False, "error": "未提供音频文件"}), 400
        
        audio_file = request.files['audio_file']
        if audio_file.filename == '':
            return jsonify({"success": False, "error": "未选择文件"}), 400
        
        # 检查文件格式
        allowed_extensions = {'.wav', '.mp3', '.m4a', '.flac', '.ogg'}
        file_extension = os.path.splitext(audio_file.filename)[1].lower()
        if file_extension not in allowed_extensions:
            return jsonify({
                "success": False, 
                "error": f"不支持的文件格式。支持的格式: {', '.join(allowed_extensions)}"
            }), 400
        
        # 保存临时文件
        temp_dir = os.getenv("TEMP_DIR", "temp")
        temp_path = os.path.join(temp_dir, f"temp_audio_{int(time.time())}{file_extension}")
        os.makedirs(temp_dir, exist_ok=True)
        audio_file.save(temp_path)
        
        try:
            # 处理音频文件
            result = service.speech_to_chinese(temp_path)
            
            # 记录处理完成时间
            processing_completed_time = time.time()
            
            # 添加服务器处理时间信息
            result["server_processing_metrics"] = {
                "request_received_time": request_received_time,
                "processing_completed_time": processing_completed_time,
                "server_processing_time": processing_completed_time - request_received_time
            }
            
            # 添加文件信息
            result["filename"] = audio_file.filename
            result["file_size"] = os.path.getsize(temp_path)
            result["file_format"] = file_extension
            
            return jsonify(result)
            
        finally:
            # 清理临时文件
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
    except Exception as e:
        logger.error(f"音频文件处理接口失败: {e}")
        
        # 记录错误发生时间
        error_time = time.time()
        
        return jsonify({
            "success": False, 
            "error": str(e),
            "server_processing_metrics": {
                "request_received_time": request_received_time,
                "processing_completed_time": error_time,
                "server_processing_time": error_time - request_received_time
            }
        }), 500

if __name__ == '__main__':
    host = os.getenv('SERVER_HOST', '0.0.0.0')
    port = int(os.getenv('SERVER_PORT', 5000))
    
    logger.info(f"启动服务器: {host}:{port}")
    app.run(host=host, port=port, debug=False)