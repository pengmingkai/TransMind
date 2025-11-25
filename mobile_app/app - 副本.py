import os
import time
import requests
import streamlit as st
import numpy as np
import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
import librosa
import threading
import queue
import json
import sys
import psutil
import platform
# 添加项目根目录到Python路径，以便导入自定义模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from download_models import SmartAudioProcessor, AudioClassifier

# 加载环境变量
load_dotenv()

class EnergyMonitor:
    """真实能耗监控器 - 使用 psutil 监控实际硬件能耗"""
    
    def __init__(self):
        # 系统信息
        self.system_info = platform.system()
        self.cpu_count = psutil.cpu_count(logical=False) or psutil.cpu_count()
        
        # 能耗系数（基于典型移动设备的经验值）
        # 这些系数用于将资源使用率转换为功率估算
        self.cpu_power_coefficient = 2.5  # 瓦特/核心 @ 100%
        self.memory_power_coefficient = 0.3  # 瓦特/GB
        self.network_power_coefficient = 0.8  # 瓦特 @ 活跃传输
        self.base_power = 1.0  # 基础功耗（屏幕、系统等）
        
        # 音频分类阈值（秒）
        self.short_audio_threshold = 10
        self.long_audio_threshold = 60
        
        # 监控状态
        self.monitoring = False
        self.start_stats = None
        self.energy_samples = []
        
        # 基准待机功耗
        self.baseline_power = None
        self.baseline_samples = []
    
    def measure_baseline_power(self, duration=2.0, interval=0.5):
        """测量系统待机基准功耗"""
        print(f"正在测量{duration}秒的系统待机功耗...")
        self.baseline_samples = []
        
        start_time = time.time()
        end_time = start_time + duration
        
        while time.time() < end_time:
            try:
                process = psutil.Process(os.getpid())
                
                # CPU使用率
                cpu_percent = process.cpu_percent(interval=0.1) / 100.0
                
                # 内存使用（GB）
                memory_gb = process.memory_info().rss / (1024**3)
                
                # 计算瞬时功率
                cpu_power = cpu_percent * self.cpu_power_coefficient * self.cpu_count
                memory_power = memory_gb * self.memory_power_coefficient
                total_power = cpu_power + memory_power + self.base_power
                
                self.baseline_samples.append({
                    'timestamp': time.time(),
                    'cpu_power': cpu_power,
                    'memory_power': memory_power,
                    'total_power': total_power
                })
                
                time.sleep(interval)
                
            except Exception as e:
                print(f"基准测量错误: {e}")
                break
        
        # 计算平均待机功率
        if self.baseline_samples:
            self.baseline_power = sum(s['total_power'] for s in self.baseline_samples) / len(self.baseline_samples)
            print(f"测得系统待机功耗: {self.baseline_power:.2f}W")
        else:
            self.baseline_power = self.base_power
            print(f"基准测量失败，使用默认值: {self.baseline_power:.2f}W")
        
        return self.baseline_power
    
    def start_monitoring(self):
        """开始监控能耗"""
        # 如果未测量基准功耗，先测量
        if self.baseline_power is None:
            self.measure_baseline_power(duration=1.0, interval=0.3)
        
        self.monitoring = True
        self.start_stats = {
            'time': time.time(),
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'memory': psutil.virtual_memory().percent,
            'network': psutil.net_io_counters(),
            'process': psutil.Process(os.getpid())
        }
        self.energy_samples = []
        
    def sample_energy(self):
        """采样当前能耗"""
        if not self.monitoring:
            return
            
        try:
            # 获取当前进程的资源使用
            process = psutil.Process(os.getpid())
            
            # CPU使用率（进程级别）
            cpu_percent = process.cpu_percent(interval=0.1) / 100.0
            
            # 内存使用（GB）
            memory_gb = process.memory_info().rss / (1024**3)
            
            # 网络IO变化
            current_net = psutil.net_io_counters()
            if self.start_stats:
                net_sent_mb = (current_net.bytes_sent - self.start_stats['network'].bytes_sent) / (1024**2)
                net_recv_mb = (current_net.bytes_recv - self.start_stats['network'].bytes_recv) / (1024**2)
            else:
                net_sent_mb = 0
                net_recv_mb = 0
            
            # 计算瞬时功率（瓦特）
            cpu_power = cpu_percent * self.cpu_power_coefficient * self.cpu_count
            memory_power = memory_gb * self.memory_power_coefficient
            network_active = 1 if (net_sent_mb > 0.1 or net_recv_mb > 0.1) else 0
            network_power = network_active * self.network_power_coefficient
            
            total_power = cpu_power + memory_power + network_power + self.base_power
            
            sample = {
                'timestamp': time.time(),
                'cpu_percent': cpu_percent * 100,
                'cpu_power': cpu_power,
                'memory_gb': memory_gb,
                'memory_power': memory_power,
                'network_sent_mb': net_sent_mb,
                'network_recv_mb': net_recv_mb,
                'network_power': network_power,
                'base_power': self.base_power,
                'total_power': total_power
            }
            
            self.energy_samples.append(sample)
            
        except Exception as e:
            print(f"能耗采样错误: {e}")
    
    def stop_monitoring(self):
        """停止监控并计算增量能耗（减去待机功耗）"""
        self.monitoring = False
        
        if not self.energy_samples or len(self.energy_samples) < 2:
            return self._get_default_energy_result()
        
        # 计算总能耗（使用梯形积分）
        total_time = self.energy_samples[-1]['timestamp'] - self.energy_samples[0]['timestamp']
        
        cpu_energy = 0
        memory_energy = 0
        network_energy = 0
        base_energy = 0
        total_energy_raw = 0
        
        for i in range(len(self.energy_samples) - 1):
            dt = self.energy_samples[i+1]['timestamp'] - self.energy_samples[i]['timestamp']
            
            # 梯形法则计算能量
            cpu_energy += (self.energy_samples[i]['cpu_power'] + self.energy_samples[i+1]['cpu_power']) / 2 * dt
            memory_energy += (self.energy_samples[i]['memory_power'] + self.energy_samples[i+1]['memory_power']) / 2 * dt
            network_energy += (self.energy_samples[i]['network_power'] + self.energy_samples[i+1]['network_power']) / 2 * dt
            base_energy += (self.energy_samples[i]['base_power'] + self.energy_samples[i+1]['base_power']) / 2 * dt
            total_energy_raw += (self.energy_samples[i]['total_power'] + self.energy_samples[i+1]['total_power']) / 2 * dt
        
        # 计算待机期间的能耗
        baseline_energy = (self.baseline_power or self.base_power) * total_time
        
        # 增量能耗 = 实际测量能耗 - 待机能耗
        incremental_energy = max(0, total_energy_raw - baseline_energy)
        
        # 按比例分配增量能耗到各个组件
        if total_energy_raw > 0:
            ratio = incremental_energy / total_energy_raw
            cpu_energy *= ratio
            memory_energy *= ratio
            network_energy *= ratio
            base_energy *= ratio
        
        total_energy = incremental_energy
        
        # 计算平均值
        avg_cpu_percent = sum(s['cpu_percent'] for s in self.energy_samples) / len(self.energy_samples)
        avg_memory_gb = sum(s['memory_gb'] for s in self.energy_samples) / len(self.energy_samples)
        total_network_sent = sum(s['network_sent_mb'] for s in self.energy_samples)
        total_network_recv = sum(s['network_recv_mb'] for s in self.energy_samples)
        
        return {
            'total_energy': total_energy,
            'cpu_energy': cpu_energy,
            'memory_energy': memory_energy,
            'network_energy': network_energy,
            'base_energy': base_energy,
            'breakdown': {
                'cpu_processing': cpu_energy,
                'memory_usage': memory_energy,
                'network_transmission': network_energy,
                'base_system': base_energy
            },
            'statistics': {
                'duration': total_time,
                'avg_cpu_percent': avg_cpu_percent,
                'avg_memory_gb': avg_memory_gb,
                'total_network_sent_mb': total_network_sent,
                'total_network_recv_mb': total_network_recv,
                'sample_count': len(self.energy_samples),
                'baseline_power': self.baseline_power,
                'baseline_energy': baseline_energy,
                'raw_energy': total_energy_raw,
                'incremental_energy': incremental_energy
            },
            'is_real_measurement': True,
            'is_incremental': True
        }
    
    def _get_default_energy_result(self):
        """返回默认能耗结果（监控失败时）"""
        return {
            'total_energy': 0,
            'cpu_energy': 0,
            'memory_energy': 0,
            'network_energy': 0,
            'base_energy': 0,
            'breakdown': {},
            'statistics': {},
            'is_real_measurement': False
        }
    
    def monitor_with_sampling(self, callback, interval=0.5):
        """在执行回调函数时监控能耗（定期采样）"""
        self.start_monitoring()
        
        # 启动采样线程
        sampling_active = True
        def sample_loop():
            while sampling_active:
                self.sample_energy()
                time.sleep(interval)
        
        sampling_thread = threading.Thread(target=sample_loop, daemon=True)
        sampling_thread.start()
        
        try:
            # 执行实际处理
            result = callback()
            return result
        finally:
            # 停止采样
            sampling_active = False
            sampling_thread.join(timeout=1.0)
            # 最后一次采样
            self.sample_energy()
    
    def classify_audio_by_duration(self, audio_duration):
        """根据音频时长分类"""
        if audio_duration <= self.short_audio_threshold:
            return "短音频"
        elif audio_duration <= self.long_audio_threshold:
            return "中音频"
        else:
            return "长音频"

class NetworkSpeedEstimator:
    """网络速度估算器 - 支持上传/下载带宽分离"""
    
    def __init__(self):
        # 上传带宽估算值（KB/s）
        self.upload_bandwidth = 200  # 默认上传带宽200KB/s
        # 下载带宽估算值（KB/s）- 上传带宽的3倍
        self.download_bandwidth = 600  # 默认下载带宽600KB/s
        # 固定延迟时间（秒）
        self.fixed_delay_time = 2.0
    
    def estimate_upload_time(self, file_size_kb, network_latency=None):
        """估算上传时间"""
        # 使用传入的网络延迟或固定延迟
        if network_latency is None:
            network_latency = self.fixed_delay_time
        
        # 上传时间 = 延迟时间 + (文件大小 / 上传带宽)
        upload_time = network_latency/2 + (file_size_kb / self.upload_bandwidth)
        return upload_time
    
    def estimate_download_time(self, file_size_kb, network_latency=None):
        """估算下载时间"""
        # 使用传入的网络延迟或固定延迟
        if network_latency is None:
            network_latency = self.fixed_delay_time
        
        # 下载时间 = 延迟时间 + (文件大小 / 下载带宽)
        download_time = network_latency/2 + (file_size_kb / self.download_bandwidth)
        return download_time
    
    def update_upload_bandwidth(self, data_size_kb, network_time, network_latency=None):
        """根据网络传输时间更新上传带宽估算"""
        # 使用传入的网络延迟或固定延迟
        if network_latency is None:
            network_latency = self.fixed_delay_time
        
        # 减去网络延迟时间
        network_time = network_time - network_latency
        if network_time <= 0:
            # 网络时间过小，可能是测量误差，跳过更新
            return False
        
        # 计算上传带宽（KB/s）
        bandwidth = data_size_kb / network_time
        self.upload_bandwidth = bandwidth
        # 下载带宽是上传带宽的3倍
        self.download_bandwidth = bandwidth * 3
        
        return True
    
    def get_estimated_bandwidth(self):
        """获取估算的带宽（返回上传带宽）"""
        return self.upload_bandwidth

class SpeechTranslationClient:
    def __init__(self):
        self.server_url = os.getenv('SERVER_BASE_URL', 'http://localhost:5000')
        self.network_threshold = int(os.getenv('NETWORK_THRESHOLD', 100))  # KB/s
        self.last_network_speed = 0
        self.audio_queue = queue.Queue()
        self.is_recording = False
        
        # 初始化本地模型（如果可用）
        self.local_whisper_model = None
        self.local_whisper_processor = None
        self.local_translator = None
        self.models_loaded = False
        
        # 基准测试结果
        self.benchmark_results = {
            'local_speech_recognition_speed': None,  # 本地语音识别速度（秒/秒音频）
            'local_translation_speed': None,        # 本地翻译速度（秒/字符）
            'local_total_processing_speed': None,   # 本地总处理速度（秒/秒音频）
            'cloud_processing_speed': None,         # 云端处理速度（秒/秒音频）
            'network_speed': None                   # 网络速度（KB/s）
        }
        
        # 云端状态缓存
        self.cloud_status_cache = {
            'last_check_time': 0,
            'cloud_processing_speed': None,
            'current_queue_size': 0,
            'real_time_speech_speed': None,
            'real_time_translation_speed': None
        }
        self.cache_duration = 30  # 缓存有效期（秒）
        
        # 后台定时任务控制
        self.background_thread = None
        self.stop_background_task = False
        
        # 智能网速估算器
        self.network_speed_estimator = NetworkSpeedEstimator()
        
        # 真实能耗监控器
        self.energy_monitor = EnergyMonitor()
        
        # 初始化智能音频处理器
        self.smart_processor = SmartAudioProcessor()
        
        # 不同音频类型的处理配置
        self.audio_type_config = {
            AudioClassifier.AUDIO_TYPE_SHORT: {
                'priority_path': 'local',  # 短音频优先本地处理
                'timeout': 3.0,  # 3秒超时
                'chunk_size': None
            },
            AudioClassifier.AUDIO_TYPE_MEDIUM: {
                'priority_path': 'auto',  # 中音频根据网络状况自动选择
                'timeout': 10.0,  # 10秒超时
                'chunk_size': None
            },
            AudioClassifier.AUDIO_TYPE_LONG: {
                'priority_path': 'auto',  # 长音频根据网络状况自动选择
                'timeout': 30.0,  # 30秒超时
                'chunk_size': 30  # 分块处理
            }
        }
        
        # 尝试预加载本地模型
        self._try_preload_models()
        # 运行初始化基准测试
        self._run_initialization_benchmark()
        # 启动后台云端状态检查
        self._start_background_cloud_check()
    
    def _try_preload_models(self):
        """尝试预加载本地模型"""
        try:
            # 检查是否安装了必要的库
            from transformers import pipeline, WhisperProcessor, WhisperForConditionalGeneration
            import torch
            import librosa
            
            # 检查模型文件是否存在
            whisper_model_path = os.getenv("WHISPER_MODEL_PATH", "../hub/models--openai--whisper-tiny/snapshots/169d4a4341b33bc18d8881c4b69c2e104e1cc0af")
            translator_path = os.getenv("TRANSLATION_MODEL_PATH", "../hub/models--Helsinki-NLP--opus-mt-en-zh/snapshots/408d9bc410a388e1d9aef112a2daba955b945255")
            
            if os.path.exists(whisper_model_path) and os.path.exists(translator_path):
                # 预加载模型
                print("开始预加载本地模型...")
                
                # 加载语音识别模型
                self.local_whisper_processor = WhisperProcessor.from_pretrained(whisper_model_path)
                self.local_whisper_model = WhisperForConditionalGeneration.from_pretrained(whisper_model_path)
                
                # 加载翻译模型
                self.local_translator = pipeline("translation", model=translator_path)
                
                self.models_loaded = True
                print("本地模型预加载完成")
            else:
                print("本地模型文件不存在，跳过预加载")
                
        except ImportError as e:
            print(f"缺少必要的库，无法预加载模型: {e}")
        except Exception as e:
            print(f"模型预加载失败: {e}")
    
    def _run_initialization_benchmark(self):
        """运行初始化基准测试"""
        print("开始运行初始化基准测试...")
        
        # 注意：网络速度由后台线程定期更新，不在此处单独测试
        
        # 如果本地模型已加载，测试本地处理速度
        if self.models_loaded:
            self._test_local_processing_speed()
        
        # 测试云端处理速度
        self._test_cloud_processing_speed()
        
        print("初始化基准测试完成")
        print(f"基准测试结果: {self.benchmark_results}")
    
    def _test_network_speed(self):
        """测试网络速度"""
        try:
            print("测试网络速度...")
            network_speed = self.measure_network_speed()
            self.benchmark_results['network_speed'] = network_speed
            print(f"网络速度测试结果: {network_speed} KB/s")
        except Exception as e:
            print(f"网络速度测试失败: {e}")
    
    def _test_local_processing_speed(self):
        """测试本地处理速度"""
        try:
            benchmark_file = "hello.mp3"
            if not os.path.exists(benchmark_file):
                print("基准测试文件不存在，跳过本地处理速度测试")
                return
            
            print("测试本地处理速度...")
            
            # 获取音频时长
            audio_duration = librosa.get_duration(path=benchmark_file)
            print(f"基准测试音频时长: {audio_duration:.2f}秒")
            
            # 测试本地语音识别速度
            print("测试本地语音识别速度...")
            speech_start = time.time()
            english_text = self._speech_to_text_local(benchmark_file)
            speech_time = time.time() - speech_start
            
            # 计算语音识别速度（秒/秒音频）
            speech_speed = speech_time / audio_duration
            self.benchmark_results['local_speech_recognition_speed'] = speech_speed
            print(f"本地语音识别速度: {speech_speed:.3f} 秒/秒音频")
            
            # 测试本地翻译速度
            print("测试本地翻译速度...")
            if english_text and len(english_text) > 0:
                translation_start = time.time()
                chinese_text = self._translate_text_local(english_text)
                translation_time = time.time() - translation_start
                
                # 计算翻译速度（秒/字符）
                char_count = len(english_text)
                translation_speed = translation_time / char_count if char_count > 0 else 0
                self.benchmark_results['local_translation_speed'] = translation_speed
                print(f"本地翻译速度: {translation_speed:.4f} 秒/字符")
            
            # 测试本地总处理速度
            print("测试本地总处理速度...")
            total_start = time.time()
            result = self.process_locally(benchmark_file)
            total_time = time.time() - total_start
            
            if result['success']:
                total_speed = total_time / audio_duration
                self.benchmark_results['local_total_processing_speed'] = total_speed
                print(f"本地总处理速度: {total_speed:.3f} 秒/秒音频")
                
        except Exception as e:
            print(f"本地处理速度测试失败: {e}")
    
    def _speech_to_text_local(self, audio_path):
        """本地语音识别（从process_locally方法中提取）"""
        try:
            # 检查模型是否已预加载
            if not self.models_loaded:
                self._try_preload_models()
                if not self.models_loaded:
                    raise Exception("本地模型加载失败")
            
            # 加载音频文件
            audio_array, sampling_rate = librosa.load(audio_path, sr=16000)
            
            # 预处理音频
            input_features = self.local_whisper_processor(
                audio_array, 
                sampling_rate=sampling_rate, 
                return_tensors="pt"
            ).input_features
            
            # 生成文本
            predicted_ids = self.local_whisper_model.generate(input_features)
            english_text = self.local_whisper_processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            
            return english_text
            
        except Exception as e:
            print(f"本地语音识别失败: {e}")
            return None
    
    def _translate_text_local(self, english_text):
        """本地文本翻译（从process_locally方法中提取）"""
        try:
            # 检查模型是否已预加载
            if not self.models_loaded:
                self._try_preload_models()
                if not self.models_loaded:
                    raise Exception("本地模型加载失败")
            
            # 翻译文本
            translation_result = self.local_translator(english_text)
            chinese_text = translation_result[0]["translation_text"]
            
            return chinese_text
            
        except Exception as e:
            print(f"本地翻译失败: {e}")
            return None
    
    def _start_background_cloud_check(self):
        """启动后台云端状态检查线程"""
        def background_check():
            while not self.stop_background_task:
                try:
                    # 执行云端状态检查
                    self._perform_cloud_status_check()
                    
                    # 等待30秒
                    for _ in range(30):
                        if self.stop_background_task:
                            break
                        time.sleep(1)
                        
                except Exception as e:
                    print(f"后台云端状态检查出错: {e}")
                    time.sleep(30)  # 出错后等待30秒再重试
        
        # 启动后台线程
        self.background_thread = threading.Thread(target=background_check, daemon=True)
        self.background_thread.start()
        print("后台云端状态检查线程已启动")
    
    def _perform_cloud_status_check(self):
        """执行云端状态检查"""
        try:
            start_time = time.time()
            response = requests.get(f"{self.server_url}/health", timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                
                # 更新缓存时间
                self.cloud_status_cache['last_check_time'] = time.time()
                
                # 获取基准测试数据
                if 'benchmark_results' in data:
                    benchmark_data = data['benchmark_results']
                    if 'total_processing_speed' in benchmark_data:
                        self.cloud_status_cache['cloud_processing_speed'] = benchmark_data['total_processing_speed']
                
                # 获取实时统计和负载信息
                if 'real_time_stats' in data:
                    real_time_data = data['real_time_stats']
                    # 使用云端返回的预计等待时间，而不是排队数量
                    self.cloud_status_cache['estimated_wait_time'] = real_time_data.get('estimated_wait_time', 0)
                    self.cloud_status_cache['current_queue_size'] = real_time_data.get('current_queue_size', 0)  # 保留用于调试
                    self.cloud_status_cache['real_time_speech_speed'] = real_time_data.get('real_time_speech_speed')
                    self.cloud_status_cache['real_time_translation_speed'] = real_time_data.get('real_time_translation_speed')
                
                # 计算并存储网络延迟时间
                response_time = time.time() - start_time
                self.last_network_latency = response_time
                
                print(f"云端状态已更新: 延迟={response_time:.3f}s")
            else:
                # 云端状态检查失败，将网络速度设为0
                self.last_network_speed = 0
                print(f"云端状态检查失败，状态码: {response.status_code}，网络速度设为0")
                
        except requests.exceptions.Timeout:
            # 请求超时，将网络速度设为0
            self.last_network_speed = 0
            print("云端状态检查超时，网络速度设为0")
        except requests.exceptions.ConnectionError:
            # 连接错误，将网络速度设为0
            self.last_network_speed = 0
            print("云端连接失败，网络速度设为0")
        except Exception as e:
            # 其他异常，将网络速度设为0
            self.last_network_speed = 0
            print(f"云端状态检查失败: {e}，网络速度设为0")
    
    def get_cloud_status(self):
        """获取云端状态（直接返回缓存数据）"""
        # 直接返回当前缓存数据，后台线程会定期更新
        return self.cloud_status_cache
    
    def _test_cloud_processing_speed(self):
        """从云端获取基准测试结果"""
        try:
            print("从云端获取基准测试结果...")
            
            # 调用云端健康检查接口获取基准测试结果
            response = requests.get(f'{self.server_url}/health')
            
            if response.status_code == 200:
                 data = response.json()
                 
                 # 获取云端基准测试结果
                 benchmark_data = data.get('benchmark_results', {})
                 cloud_speed = benchmark_data.get('total_processing_speed')
                 
                 if cloud_speed:
                     print(f"从云端获取处理速度: {cloud_speed:.3f}秒/秒音频")
                     self.benchmark_results['cloud_processing_speed'] = cloud_speed
                 else:
                     print("云端未返回处理速度数据")
            else:
                print(f"获取云端基准测试结果失败: {response.status_code}")
                
        except Exception as e:
            print(f"获取云端基准测试结果出错: {e}")
    
    def measure_network_speed(self):
        """获取网络速度（使用智能网速估算器）"""
        # 使用智能网速估算器获取基于历史业务数据的带宽估算
        return self.network_speed_estimator.get_estimated_bandwidth()
    
    def estimate_local_processing_time(self, audio_duration):
        """估算本地处理时间（基于音频时长和基准测试数据）"""
        # 基于语速估算处理时间
        # 正常人语速：120字/分钟 = 2字/秒
        estimated_word_count = audio_duration * 2  # 估算音频中的字数
        
        # 语音识别时间（基于音频时长）
        if 'local_speech_recognition_speed' in self.benchmark_results:
            # 使用基准测试得到的语音识别速度
            recognition_speed = self.benchmark_results['local_speech_recognition_speed']
            recognition_time = audio_duration * recognition_speed
        else:
            recognition_time = audio_duration * 0.5  # 默认语音识别时间
        
        # 翻译时间
        if 'local_translation_speed' in self.benchmark_results:
            # 使用基准测试得到的翻译速度
            translation_speed = self.benchmark_results['local_translation_speed']
            translation_time = estimated_word_count * translation_speed
        else:
            translation_time = estimated_word_count * 0.1  # 默认翻译时间
        
        # 如果基准测试数据不完整，显示警告
        if not ('local_speech_recognition_speed' in self.benchmark_results and 
                'local_translation_speed' in self.benchmark_results):
            st.warning("本地处理基准测试数据不完整，部分使用默认值估算")
        
        return recognition_time + translation_time
    
    def estimate_local_processing_energy(self, audio_duration):
        """预估本地处理能耗（简单估算，用于路径选择）"""
        processing_time = self.estimate_local_processing_time(audio_duration)
        # 基于处理时间和CPU功率的简单估算
        estimated_cpu_power = 3.0  # 瓦特
        estimated_base_power = 1.0  # 瓦特
        total_power = estimated_cpu_power + estimated_base_power
        total_energy = total_power * processing_time
        
        return {
            'total_energy': total_energy,
            'cpu_energy': estimated_cpu_power * processing_time,
            'memory_energy': 0,
            'network_energy': 0,
            'base_energy': estimated_base_power * processing_time,
            'is_real_measurement': False
        }
    
    def estimate_hybrid_processing_time(self, audio_duration, network_speed):
        """估算混合处理时间（考虑负载）"""
        # 基于语速估算文本长度：正常人语速120字/分钟 = 2字/秒
        estimated_word_count = audio_duration * 2
        estimated_text_length = estimated_word_count * 2  # 假设平均每个字2个字符
        
        # 本地语音识别时间
        if 'local_speech_recognition_speed' in self.benchmark_results:
            local_speech_speed = self.benchmark_results['local_speech_recognition_speed']
            local_speech_time = audio_duration * local_speech_speed
        else:
            local_speech_time = audio_duration * 0.6  # 默认语音识别时间
        
        # 获取云端状态
        cloud_status = self.get_cloud_status()
        
        # 服务器翻译时间（优先使用实时数据）
        if cloud_status['real_time_translation_speed'] is not None:
            # 使用实时翻译速度
            translation_speed = cloud_status['real_time_translation_speed']
            server_translation_time = estimated_word_count * translation_speed
        elif 'cloud_translation_speed' in self.benchmark_results:
            # 使用基准测试得到的云端翻译速度
            translation_speed = self.benchmark_results['cloud_translation_speed']
            server_translation_time = estimated_word_count * translation_speed
        else:
            # 使用默认翻译速度
            translation_speed = 0.05  # 秒/字
            server_translation_time = estimated_word_count * translation_speed
        
        # 使用云端返回的预计等待时间
        estimated_wait_time = cloud_status.get('estimated_wait_time', 0)
        if estimated_wait_time > 0:
            server_translation_time += estimated_wait_time
        
        # 网络传输时间（只传输文本，假设文本大小为estimated_text_length字节）
        text_size_kb = estimated_text_length / 1024  # 转换为KB
        upload_time = self.network_speed_estimator.estimate_upload_time(text_size_kb, self.last_network_latency)
        download_time = self.network_speed_estimator.estimate_download_time(text_size_kb, self.last_network_latency)
        
        return local_speech_time + server_translation_time + upload_time + download_time
    
    def estimate_hybrid_processing_energy(self, audio_duration, network_speed):
        """预估混合处理能耗（简单估算，用于路径选择）"""
        processing_time = self.estimate_hybrid_processing_time(audio_duration, network_speed)
        # 简单估算：混合模式下CPU功率较低，但有网络功率
        estimated_cpu_power = 1.5  # 瓦特
        estimated_network_power = 0.8  # 瓦特
        estimated_base_power = 1.0  # 瓦特
        total_power = estimated_cpu_power + estimated_network_power + estimated_base_power
        total_energy = total_power * processing_time
        
        return {
            'total_energy': total_energy,
            'cpu_energy': estimated_cpu_power * processing_time,
            'memory_energy': 0,
            'network_energy': estimated_network_power * processing_time,
            'base_energy': estimated_base_power * processing_time,
            'is_real_measurement': False
        }
    
    def estimate_cloud_processing_time(self, audio_duration, network_speed):
        """估算云端处理时间（考虑负载）"""
        # 基于语速估算文本长度：正常人语速120字/分钟 = 2字/秒
        estimated_word_count = audio_duration * 2
        
        # 获取云端状态
        cloud_status = self.get_cloud_status()
        
        # 语音识别时间
        if cloud_status['real_time_speech_speed'] is not None:
            # 使用实时语音识别速度
            speech_speed = cloud_status['real_time_speech_speed']
            speech_time = audio_duration * speech_speed
        elif 'cloud_speech_speed' in self.benchmark_results:
            # 使用基准测试得到的云端语音识别速度
            speech_speed = self.benchmark_results['cloud_speech_speed']
            speech_time = audio_duration * speech_speed
        else:
            speech_time = audio_duration * 0.2  # 默认语音识别时间
        
        # 翻译时间
        if cloud_status['real_time_translation_speed'] is not None:
            # 使用实时翻译速度
            translation_speed = cloud_status['real_time_translation_speed']
            translation_time = estimated_word_count * translation_speed
        elif 'cloud_translation_speed' in self.benchmark_results:
            # 使用基准测试得到的云端翻译速度
            translation_speed = self.benchmark_results['cloud_translation_speed']
            translation_time = estimated_word_count * translation_speed
        else:
            translation_time = estimated_word_count * 0.05  # 默认翻译时间
        
        # 服务器处理时间
        processing_time = speech_time + translation_time
        
        # 使用云端返回的预计等待时间
        estimated_wait_time = cloud_status.get('estimated_wait_time', 0)
        if estimated_wait_time > 0:
            processing_time += estimated_wait_time
        
        # 计算网络传输时间（假设音频文件大小为音频时长 * 16KB/s）
        audio_size_kb = audio_duration * 16  # 16KB/s 音频数据率
        upload_time = self.network_speed_estimator.estimate_upload_time(audio_size_kb, self.last_network_latency)
        
        # 结果传输时间（假设结果大小为1KB）
        download_time = self.network_speed_estimator.estimate_download_time(1, self.last_network_latency)
        
        return processing_time + upload_time + download_time
    
    def estimate_cloud_processing_energy(self, audio_duration, network_speed):
        """预估云端处理能耗（简单估算，用于路径选择）"""
        processing_time = self.estimate_cloud_processing_time(audio_duration, network_speed)
        # 简单估算：云端CPU空闲，但网络活跃
        estimated_cpu_power = 0.5  # 瓦特
        estimated_network_power = 1.0  # 瓦特
        estimated_base_power = 1.0  # 瓦特
        total_power = estimated_cpu_power + estimated_network_power + estimated_base_power
        total_energy = total_power * processing_time
        
        return {
            'total_energy': total_energy,
            'cpu_energy': estimated_cpu_power * processing_time,
            'memory_energy': 0,
            'network_energy': estimated_network_power * processing_time,
            'base_energy': estimated_base_power * processing_time,
            'is_real_measurement': False
        }
    
    def choose_optimal_path(self, audio_duration):
        """选择最优处理路径（基于基准测试数据和负载感知）"""
        network_speed = self.measure_network_speed()
        
        # 获取云端状态
        cloud_status = self.get_cloud_status()
        
        # 估算三种路径的处理时间
        local_time = self.estimate_local_processing_time(audio_duration)
        hybrid_time = self.estimate_hybrid_processing_time(audio_duration, network_speed)
        cloud_time = self.estimate_cloud_processing_time(audio_duration, network_speed)
        
        # 估算三种路径的能耗
        local_energy = self.estimate_local_processing_energy(audio_duration)
        hybrid_energy = self.estimate_hybrid_processing_energy(audio_duration, network_speed)
        cloud_energy = self.estimate_cloud_processing_energy(audio_duration, network_speed)
        
        # 音频类型分类
        audio_type = self.energy_monitor.classify_audio_by_duration(audio_duration)
        
        # 检查是否使用了基准测试数据
        local_benchmark_used = ('local_speech_recognition_speed' in self.benchmark_results and 
                               'local_translation_speed' in self.benchmark_results)
        hybrid_benchmark_used = ('local_speech_recognition_speed' in self.benchmark_results and 
                                'cloud_translation_speed' in self.benchmark_results)
        cloud_benchmark_used = ('cloud_speech_speed' in self.benchmark_results and 
                               'cloud_translation_speed' in self.benchmark_results)
        
        # 检查是否使用了实时数据
        real_time_used = cloud_status['real_time_speech_speed'] is not None and cloud_status['real_time_translation_speed'] is not None
        
        st.info(f"音频类型: {audio_type} (时长: {audio_duration:.1f}秒)")
        st.info(f"网络速度: {network_speed:.1f} KB/s")
        st.info(f"云端队列长度: {cloud_status['current_queue_size']} 个任务")
        
        # 显示延迟估算
        st.info(f"**延迟估算:**")
        st.info(f"  • 本地处理: {local_time:.2f}秒 {'(基于基准测试)' if local_benchmark_used else '(基于经验值)'}")
        st.info(f"  • 混合处理: {hybrid_time:.2f}秒 {'(基于实时数据)' if real_time_used else '(基于基准测试)' if hybrid_benchmark_used else '(基于经验值)'}")
        st.info(f"  • 云端处理: {cloud_time:.2f}秒 {'(基于实时数据)' if real_time_used else '(基于基准测试)' if cloud_benchmark_used else '(基于经验值)'}")
        
        # 显示能耗估算
        st.info(f"**能耗估算:**")
        st.info(f"  • 本地处理: {local_energy['total_energy']:.2f}焦耳 (CPU: {local_energy['cpu_energy']:.2f}J, 基础: {local_energy['base_energy']:.2f}J)")
        st.info(f"  • 混合处理: {hybrid_energy['total_energy']:.2f}焦耳 (CPU: {hybrid_energy['cpu_energy']:.2f}J, 网络: {hybrid_energy['network_energy']:.2f}J, 基础: {hybrid_energy['base_energy']:.2f}J)")
        st.info(f"  • 云端处理: {cloud_energy['total_energy']:.2f}焦耳 (CPU: {cloud_energy['cpu_energy']:.2f}J, 网络: {cloud_energy['network_energy']:.2f}J, 基础: {cloud_energy['base_energy']:.2f}J)")
        
        # 选择最优路径
        if network_speed <= 0:
            # 网络完全不可用，只能尝试本地处理
            st.warning("网络不可用，尝试本地处理")
            return "local"
        elif network_speed < self.network_threshold:
            # 网络较差，选择最优路径
            times = {
                "local": local_time,
                "hybrid": hybrid_time,
                "cloud": cloud_time
            }
            best_path = min(times, key=times.get)
            
            if best_path == "local":
                st.warning("网络状况较差且本地处理最快，选择本地处理")
            elif best_path == "hybrid":
                st.success("网络状况一般，混合处理最快，选择混合处理")
            else:
                st.success("虽然网络较差，但云端处理最快，选择云端处理")
            
            return best_path
        else:
            # 网络良好，选择最优路径
            times = {
                "local": local_time,
                "hybrid": hybrid_time,
                "cloud": cloud_time
            }
            best_path = min(times, key=times.get)
            
            if best_path == "local":
                st.success("本地处理最快，选择本地处理")
            elif best_path == "hybrid":
                st.success("混合处理最快，选择混合处理")
            else:
                st.success("云端处理最快，选择云端处理")
            
            return best_path
    
    def process_locally(self, audio_path):
        """本地处理（使用预加载的本地模型）"""
        try:
            # 检查是否安装了必要的库
            from transformers import pipeline, WhisperProcessor, WhisperForConditionalGeneration
            import torch
            import librosa
        except ImportError:
            st.error("本地处理需要安装transformers和torch库，请运行: pip install transformers torch librosa")
            return None
        
        try:
            # 检查模型是否已预加载
            if not self.models_loaded:
                with st.spinner("加载本地模型..."):
                    # 如果模型未预加载，尝试加载
                    self._try_preload_models()
                    
                    if not self.models_loaded:
                        st.error("本地模型加载失败，请检查模型文件是否存在")
                        return None
            
            # 启动能耗监控
            self.energy_monitor.start_monitoring()
            
            # 启动定期采样线程
            sampling_active = [True]
            def sample_loop():
                while sampling_active[0]:
                    self.energy_monitor.sample_energy()
                    time.sleep(0.5)
            
            sampling_thread = threading.Thread(target=sample_loop, daemon=True)
            sampling_thread.start()
            
            # 语音识别
            start_time = time.time()
            with st.spinner("正在进行语音识别..."):
                # 加载音频文件
                audio_array, sampling_rate = librosa.load(audio_path, sr=16000)
                
                # 预处理音频
                input_features = self.local_whisper_processor(
                    audio_array, 
                    sampling_rate=sampling_rate, 
                    return_tensors="pt"
                ).input_features
                
                # 生成文本
                predicted_ids = self.local_whisper_model.generate(input_features)
                english_text = self.local_whisper_processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            
            # 翻译
            with st.spinner("正在进行翻译..."):
                translation_result = self.local_translator(english_text)
                chinese_text = translation_result[0]["translation_text"]
            
            # 停止采样线程
            sampling_active[0] = False
            sampling_thread.join(timeout=1.0)
            self.energy_monitor.sample_energy()  # 最后一次采样
            
            # 计算处理时间
            processing_time = time.time() - start_time
            
            # 获取真实能耗监控结果
            energy_info = self.energy_monitor.stop_monitoring()
            
            # 返回结果
            return {
                'success': True,
                'english_text': english_text,
                'chinese_text': chinese_text,
                'processing_time': round(processing_time, 2),  # 实际处理时间，保留2位小数
                'processing_path': 'local',
                'energy_consumption': energy_info,
                'file_info': {
                    'filename': os.path.basename(audio_path),
                    'size': os.path.getsize(audio_path)
                }
            }
            
        except Exception as e:
            st.error(f"本地处理失败: {e}")
            st.info("建议检查本地模型文件是否存在，或切换到云端处理")
            return None
    
    def process_hybrid(self, audio_path):
        """混合处理：手机识别 + 服务器翻译"""
        try:
            # 检查是否安装了必要的库
            from transformers import WhisperProcessor, WhisperForConditionalGeneration
            import torch
            import librosa
        except ImportError:
            st.error("混合处理需要安装transformers和torch库，请运行: pip install transformers torch librosa")
            return None
        
        try:
            # 检查模型是否已预加载
            if not self.models_loaded:
                with st.spinner("加载本地模型..."):
                    # 如果模型未预加载，尝试加载
                    self._try_preload_models()
                    
                    if not self.models_loaded:
                        st.error("本地模型加载失败，请检查模型文件是否存在")
                        return None
            
            # 启动能耗监控
            self.energy_monitor.start_monitoring()
            
            # 启动定期采样线程
            sampling_active = [True]
            def sample_loop():
                while sampling_active[0]:
                    self.energy_monitor.sample_energy()
                    time.sleep(0.5)
            
            sampling_thread = threading.Thread(target=sample_loop, daemon=True)
            sampling_thread.start()
            
            start_time = time.time()
            
            # 步骤1：本地语音识别
            with st.spinner("正在进行本地语音识别..."):
                # 加载音频文件
                audio_array, sampling_rate = librosa.load(audio_path, sr=16000)
                
                # 预处理音频
                input_features = self.local_whisper_processor(
                    audio_array, 
                    sampling_rate=sampling_rate, 
                    return_tensors="pt"
                ).input_features
                
                # 生成文本
                predicted_ids = self.local_whisper_model.generate(input_features)
                english_text = self.local_whisper_processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            
            # 步骤2：服务器翻译
            with st.spinner("正在使用服务器翻译..."):
                # 估算文本大小
                text_size_kb = len(english_text.encode('utf-8')) / 1024
                
                # 记录请求开始时间
                request_start_time = time.time()
                
                # 调用服务器翻译接口
                data = {'text': english_text}
                response = requests.post(
                    f"{self.server_url}/translate",
                    json=data,
                    timeout=10
                )
                
                # 记录请求完成时间
                request_end_time = time.time()
                
                if response.status_code == 200:
                    result = response.json()
                    if result['success']:
                        chinese_text = result['translated_text']
                        
                        # 更新网速估算器
                        if 'server_processing_metrics' in result:
                            server_metrics = result['server_processing_metrics']
                            server_processing_time = server_metrics.get('server_processing_time', 0)
                            
                            # 计算实际网络传输时间
                            total_time = request_end_time - request_start_time
                            network_time = total_time - server_processing_time
                            
                            # 更新上传带宽估算器
                            self.network_speed_estimator.update_upload_bandwidth(
                                data_size_kb=text_size_kb,
                                network_time=network_time,
                                network_latency=self.last_network_latency
                            )
                    else:
                        st.error(f"服务器翻译失败: {result.get('error', '未知错误')}")
                        # 翻译失败时尝试本地翻译
                        translation_result = self.local_translator(english_text)
                        chinese_text = translation_result[0]["translation_text"]
                        st.info("服务器翻译失败，已切换到本地翻译")
                else:
                    # 服务器错误，更新网速估算器为0
                    self.network_speed_estimator.update_upload_bandwidth(
                        data_size_kb=text_size_kb,
                        network_time=float('inf'),  # 表示传输失败
                        network_latency=self.last_network_latency
                    )
                    st.error(f"翻译服务错误: {response.status_code}")
                    # 服务器错误时尝试本地翻译
                    translation_result = self.local_translator(english_text)
                    chinese_text = translation_result[0]["translation_text"]
                    st.info("服务器不可用，已切换到本地翻译")
            
            # 停止采样线程
            sampling_active[0] = False
            sampling_thread.join(timeout=1.0)
            self.energy_monitor.sample_energy()  # 最后一次采样
            
            # 计算处理时间
            processing_time = time.time() - start_time
            
            # 获取真实能耗监控结果
            energy_info = self.energy_monitor.stop_monitoring()
            
            # 返回结果
            return {
                'success': True,
                'english_text': english_text,
                'chinese_text': chinese_text,
                'processing_time': round(processing_time, 2),
                'processing_path': 'hybrid',
                'energy_consumption': energy_info,
                'file_info': {
                    'filename': os.path.basename(audio_path),
                    'size': os.path.getsize(audio_path)
                }
            }
            
        except requests.exceptions.Timeout:
            # 请求超时，更新网速估算器为0
            st.error("翻译请求超时，网络连接可能已中断")
            st.info("建议检查网络连接或切换到其他处理模式")
            return None
            
        except requests.exceptions.ConnectionError:
            # 连接错误，更新网速估算器为0
            st.error("翻译连接失败")
            st.info("建议检查网络连接或切换到其他处理模式")
            return None
            
        except Exception as e:
            st.error(f"混合处理失败: {e}")
            st.info("建议检查网络连接或切换到其他处理模式")
            return None
    
    def process_in_cloud(self, audio_path):
        """云端处理"""
        try:
            # 检查网络状态
            current_bandwidth = self.network_speed_estimator.get_estimated_bandwidth()
            if current_bandwidth < 10:  # 网络极差
                st.error("网络连接失败，无法使用云端处理")
                return None
            
            # 获取音频文件大小
            audio_size_kb = os.path.getsize(audio_path) / 1024
            
            # 启动能耗监控
            self.energy_monitor.start_monitoring()
            
            # 启动定期采样线程
            sampling_active = [True]
            def sample_loop():
                while sampling_active[0]:
                    self.energy_monitor.sample_energy()
                    time.sleep(0.5)
            
            sampling_thread = threading.Thread(target=sample_loop, daemon=True)
            sampling_thread.start()
            
            # 记录请求开始时间
            request_start_time = time.time()
            
            # 上传音频文件到服务器
            with open(audio_path, 'rb') as audio_file:
                files = {'audio': audio_file}
                response = requests.post(
                    f"{self.server_url}/speech-to-chinese",
                    files=files,
                    timeout=30
                )
            
            # 记录请求完成时间
            request_end_time = time.time()
            
            if response.status_code == 200:
                result = response.json()
                if result['success']:
                    # 更新网速估算器
                    if 'server_processing_metrics' in result:
                        server_metrics = result['server_processing_metrics']
                        server_processing_time = server_metrics.get('server_processing_time', 0)
                        
                        # 计算实际网络传输时间
                        total_time = request_end_time - request_start_time
                        network_time = total_time - server_processing_time
                        
                        # 更新上传带宽估算器
                        self.network_speed_estimator.update_upload_bandwidth(
                            data_size_kb=audio_size_kb,
                            network_time=network_time,
                            network_latency=self.last_network_latency
                        )
                    
                    # 停止采样线程
                    sampling_active[0] = False
                    sampling_thread.join(timeout=1.0)
                    self.energy_monitor.sample_energy()  # 最后一次采样
                    
                    # 获取真实能耗监控结果
                    energy_info = self.energy_monitor.stop_monitoring()
                    
                    # 添加能耗信息到结果中
                    result['energy_consumption'] = energy_info
                    
                    return result
                else:
                    st.error(f"云端处理失败: {result.get('error', '未知错误')}")
            else:
                # 服务器错误，更新网速估算器为0
                self.network_speed_estimator.update_upload_bandwidth(
                    data_size_kb=audio_size_kb,
                    network_time=float('inf'),  # 表示传输失败
                    network_latency=self.last_network_latency
                )
                st.error(f"服务器错误: {response.status_code}")
                
        except requests.exceptions.Timeout:
            # 请求超时，更新网速估算器为0
            self.network_speed_estimator.update_upload_bandwidth(
                data_size_kb=audio_size_kb,
                network_time=float('inf'),  # 表示传输失败
                network_latency=self.last_network_latency
            )
            st.error("请求超时，网络连接可能已中断")
            # 网络中断时切换到本地处理
            return self.process_locally(audio_path)
            
        except requests.exceptions.ConnectionError:
            # 连接错误，更新网速估算器为0
            self.network_speed_estimator.update_upload_bandwidth(
                data_size_kb=audio_size_kb,
                network_time=float('inf'),  # 表示传输失败
                network_latency=self.last_network_latency
            )
            st.error("云端连接失败")
            # 连接失败时切换到本地处理
            return self.process_locally(audio_path)
            
        except Exception as e:
            # 其他异常，更新网速估算器为0
            self.network_speed_estimator.update_upload_bandwidth(
                data_size_kb=audio_size_kb,
                network_time=float('inf'),  # 表示传输失败
                network_latency=self.last_network_latency
            )
            st.error(f"云端处理异常: {e}")
            # 异常时尝试本地处理
            return self.process_locally(audio_path)
        
        return None

    def process_audio(self, audio_path, processing_mode="auto"):
        """处理音频文件，根据音频类型和处理模式选择最优路径"""
        try:
            # 步骤1：获取音频基本信息
            audio_duration = self.get_audio_duration(audio_path)
            
            # 步骤2：确定处理路径
            # 如果用户指定了处理模式，优先使用用户选择
            if processing_mode != "auto":
                selected_path = processing_mode
            else:
                # 智能选择模式，根据网络状况自动选择
                selected_path = self.choose_optimal_path(audio_duration)
            
            # 步骤3：根据选择的路径进行处理
            print(f"为音频选择处理路径：{selected_path}")
            
            if selected_path == "local":
                result = self.process_locally(audio_path)
            elif selected_path == "hybrid":
                result = self.process_hybrid(audio_path)
            else:  # cloud
                # 对于长音频，可能需要特殊处理
                if audio_duration > 60:  # 假设60秒以上为长音频
                    # 长音频分块处理逻辑
                    result = self._process_long_audio_in_chunks(audio_path)
                else:
                    result = self.process_in_cloud(audio_path)
            
            # 步骤4：添加音频信息到结果中
            if result and 'audio_info' not in result:
                result['audio_info'] = {}
                result['audio_info'].update({
                    'duration': audio_duration
                })
            
            return result
            
        except Exception as e:
            print(f"音频处理失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'audio_info': {
                    'duration': None
                }
            }
    
    def _process_long_audio_in_chunks(self, audio_path, chunk_size=30):
        """处理长音频文件，分块处理以优化内存使用"""
        print(f"开始分块处理长音频，每块{chunk_size}秒")
        
        try:
            # 获取音频总时长
            total_duration = self.get_audio_duration(audio_path)
            total_chunks = int(np.ceil(total_duration / chunk_size))
            
            # 读取完整音频
            audio, sr = librosa.load(audio_path, sr=16000)
            
            results = {
                'success': True,
                'total_chunks': total_chunks,
                'processed_chunks': 0,
                'english_text': '',
                'chinese_text': '',
                'processing_time': 0
            }
            
            start_time = time.time()
            transcription_parts = []
            translation_parts = []
            
            # 分块处理
            for i in range(total_chunks):
                print(f"处理块 {i+1}/{total_chunks}")
                
                # 计算当前块的开始和结束位置
                start_sample = int(i * chunk_size * sr)
                end_sample = min(int((i + 1) * chunk_size * sr), len(audio))
                
                # 提取当前块
                chunk = audio[start_sample:end_sample]
                
                # 保存当前块为临时文件
                temp_chunk_path = f"temp_chunk_{i}.wav"
                sf.write(temp_chunk_path, chunk, sr)
                
                try:
                    # 处理当前块
                    chunk_result = self.process_in_cloud(temp_chunk_path)
                    
                    if chunk_result.get('success', False):
                        transcription_parts.append(chunk_result.get('english_text', ''))
                        translation_parts.append(chunk_result.get('chinese_text', ''))
                        results['processed_chunks'] += 1
                finally:
                    # 清理临时文件
                    if os.path.exists(temp_chunk_path):
                        os.remove(temp_chunk_path)
            
            # 合并结果
            results['english_text'] = ' '.join(transcription_parts)
            results['chinese_text'] = ' '.join(translation_parts)
            results['processing_time'] = time.time() - start_time
            
            print(f"长音频分块处理完成，成功处理 {results['processed_chunks']}/{total_chunks} 块")
            
            return results
            
        except Exception as e:
            print(f"长音频分块处理失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'message': '长音频分块处理失败'
            }

    def get_audio_duration(self, audio_path):
        """获取音频时长"""
        try:
            return librosa.get_duration(path=audio_path)
        except:
            return 10  # 默认时长
    
    def translate_text(self, text):
        """翻译文本"""
        try:
            data = {'text': text}
            response = requests.post(
                f"{self.server_url}/translate",
                json=data,
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                if result['success']:
                    return result['translated_text']
                else:
                    st.error(f"翻译失败: {result.get('error', '未知错误')}")
            else:
                st.error(f"翻译服务错误: {response.status_code}")
                
        except Exception as e:
            st.error(f"翻译异常: {e}")
        
        return None

# 录音功能
def record_audio(duration=10, sample_rate=16000):
    """录制音频"""
    st.info(f"开始录音，时长: {duration}秒...")
    
    # 录制音频
    audio_data = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype='float32'
    )
    sd.wait()  # 等待录制完成
    
    st.success("录音完成!")
    return audio_data.flatten(), sample_rate

def save_audio(audio_data, sample_rate, filename="recorded_audio.wav"):
    """保存音频文件"""
    temp_dir = os.getenv("TEMP_DIR", "temp")
    filepath = os.path.join(temp_dir, filename)
    os.makedirs(temp_dir, exist_ok=True)
    
    sf.write(filepath, audio_data, sample_rate)
    return filepath

# Streamlit界面
def main():
    st.set_page_config(
        page_title="智能语音翻译应用",
        page_icon="🎤",
        layout="wide"
    )
    
    st.title("🎤 智能语音翻译应用")
    st.markdown("支持三种处理路径：本地处理、云端处理、智能路径选择")
    
    # 初始化客户端
    if 'client' not in st.session_state:
        st.session_state.client = SpeechTranslationClient()
    
    client = st.session_state.client
    
    # 侧边栏配置
    st.sidebar.header("配置选项")
    recording_duration = st.sidebar.slider("录音时长(秒)", 5, 30, 10)
    processing_mode_sidebar = st.sidebar.selectbox(
        "处理模式",
        ["智能选择", "强制本地", "强制混合", "强制云端"]
    )
    
    # 主界面处理模式选择
    st.header("处理模式")
    processing_mode = st.radio(
        "选择处理模式:",
        ["自动选择", "本地处理", "混合处理", "云端处理"],
        index=0,
        help="自动选择会根据网络状况和音频大小智能选择最优处理方式"
    )
    
    # 映射处理模式
    mode_mapping = {
        "自动选择": "auto",
        "本地处理": "local",
        "混合处理": "hybrid",
        "云端处理": "cloud"
    }
    
    selected_mode = mode_mapping[processing_mode]
    
    # 映射侧边栏处理模式
    sidebar_mode_mapping = {
        "智能选择": "auto",
        "强制本地": "local",
        "强制混合": "hybrid",
        "强制云端": "cloud"
    }
    
    # 如果侧边栏选择了模式，则覆盖主界面的选择
    if processing_mode_sidebar != "智能选择":
        selected_mode = sidebar_mode_mapping[processing_mode_sidebar]
    
    # 主界面
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("音频输入")
        
        # 录音控制
        st.subheader("录音控制")
        if st.button("开始录音", key="record"):
            audio_data, sample_rate = record_audio(recording_duration)
            
            # 保存录音
            audio_path = save_audio(audio_data, sample_rate)
            st.session_state.audio_path = audio_path
            st.session_state.audio_duration = recording_duration
            st.session_state.audio_source = "recording"
            
            # 显示音频波形
            st.subheader("录音波形")
            st.line_chart(audio_data[:1000])  # 显示前1000个采样点
        
        # 文件上传
        st.subheader("上传音频文件")
        uploaded_file = st.file_uploader(
            "选择音频文件", 
            type=['wav', 'mp3', 'm4a', 'flac', 'ogg'],
            help="支持 WAV, MP3, M4A, FLAC, OGG 格式"
        )
        
        if uploaded_file is not None:
            # 保存上传的文件
            file_extension = os.path.splitext(uploaded_file.name)[1].lower()
            temp_dir = os.getenv("TEMP_DIR", "temp")
            temp_path = os.path.join(temp_dir, f"uploaded_{int(time.time())}{file_extension}")
            os.makedirs(temp_dir, exist_ok=True)
            
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.session_state.audio_path = temp_path
            st.session_state.audio_source = "upload"
            st.session_state.uploaded_filename = uploaded_file.name
            
            # 显示文件信息
            st.success(f"文件上传成功: {uploaded_file.name}")
            
            # 估算音频时长
            try:
                audio_duration = librosa.get_duration(path=temp_path)
                st.session_state.audio_duration = audio_duration
                st.info(f"音频时长: {audio_duration:.1f}秒")
            except Exception as e:
                st.warning(f"无法获取音频时长: {e}")
                st.session_state.audio_duration = 10  # 默认时长
            
            # 上传后自动开始处理
            st.session_state.auto_process = True
    
    with col2:
        st.header("处理结果")
        
        if 'audio_path' in st.session_state:
            audio_path = st.session_state.audio_path
            audio_duration = st.session_state.audio_duration
            audio_source = st.session_state.get('audio_source', 'recording')
            
            # 显示音频来源信息
            if audio_source == "upload":
                filename = st.session_state.get('uploaded_filename', '未知文件')
                st.info(f"当前处理文件: {filename}")
            else:
                st.info("当前处理录音文件")
            
            # 自动处理逻辑
            auto_process = st.session_state.get('auto_process', False)
            if auto_process or st.button("开始处理", key="process"):
                # 清除自动处理标记，避免重复处理
                if auto_process:
                    st.session_state.auto_process = False
                
                with st.spinner("处理中..."):
                    # 选择处理路径
                    if selected_mode == "auto":
                        path = client.choose_optimal_path(audio_duration)
                    elif selected_mode == "local":
                        path = "local"
                        st.info("强制使用本地处理")
                    elif selected_mode == "hybrid":
                        path = "hybrid"
                        st.info("强制使用混合处理")
                    else:
                        path = "cloud"
                        st.info("强制使用云端处理")
                    
                    # 执行处理
                    if path == "local":
                        result = client.process_locally(audio_path)
                    elif path == "hybrid":
                        result = client.process_hybrid(audio_path)
                    else:
                        result = client.process_in_cloud(audio_path)
                    
                    # 显示结果
                    if result:
                        st.success("处理完成!")
                        
                        col_result1, col_result2 = st.columns(2)
                        
                        with col_result1:
                            st.subheader("英文识别结果")
                            st.text_area("英文文本", result.get('english_text', ''), height=100, key="english_result")
                        
                        with col_result2:
                            st.subheader("中文翻译结果")
                            st.text_area("中文文本", result.get('chinese_text', ''), height=100, key="chinese_result")
                        
                        st.info(f"处理时间: {result.get('processing_time', 0)}秒")
                        
                        # 显示处理路径
                        path_display = {
                            'local': '本地',
                            'hybrid': '混合',
                            'cloud': '云端'
                        }
                        st.info(f"处理路径: {path_display.get(path, '未知')}")
                        
                        # 显示能耗信息
                        if 'energy_consumption' in result:
                            energy_info = result['energy_consumption']
                            audio_type = client.energy_monitor.classify_audio_by_duration(audio_duration)
                            is_real = energy_info.get('is_real_measurement', False)
                            
                            st.subheader("能耗分析")
                            measurement_type = "🔬 真实测量" if is_real else "📊 估算值"
                            st.success(f"{measurement_type} | 音频类型: {audio_type} | 总能耗: {energy_info['total_energy']:.2f} 焦耳")
                            
                            # 能耗详细信息
                            if is_real:
                                col_energy1, col_energy2, col_energy3, col_energy4 = st.columns(4)
                                with col_energy1:
                                    st.metric("CPU能耗", f"{energy_info['cpu_energy']:.2f} J")
                                with col_energy2:
                                    st.metric("内存能耗", f"{energy_info.get('memory_energy', 0):.2f} J")
                                with col_energy3:
                                    st.metric("网络能耗", f"{energy_info['network_energy']:.2f} J")
                                with col_energy4:
                                    st.metric("基础能耗", f"{energy_info.get('base_energy', 0):.2f} J")
                            else:
                                col_energy1, col_energy2, col_energy3 = st.columns(3)
                                with col_energy1:
                                    st.metric("CPU能耗", f"{energy_info['cpu_energy']:.2f} J")
                                with col_energy2:
                                    st.metric("网络能耗", f"{energy_info['network_energy']:.2f} J")
                                with col_energy3:
                                    st.metric("基础能耗", f"{energy_info.get('base_energy', 0):.2f} J")
                            
                            # 能耗细分
                            if 'breakdown' in energy_info and energy_info['breakdown']:
                                with st.expander("查看能耗详细分解"):
                                    breakdown = energy_info['breakdown']
                                    component_display = {
                                        'cpu_processing': 'CPU处理',
                                        'memory_usage': '内存使用',
                                        'network_transmission': '网络传输',
                                        'base_system': '基础系统',
                                        'local_speech_recognition': '本地语音识别',
                                        'waiting_server': '等待服务器',
                                        'screen_display': '屏幕显示'
                                    }
                                    for component, value in breakdown.items():
                                        st.write(f"• {component_display.get(component, component)}: {value:.2f}焦耳")
                            
                            # 显示统计信息（真实测量时）
                            if is_real and 'statistics' in energy_info:
                                stats = energy_info['statistics']
                                with st.expander("查看详细统计"):
                                    st.write(f"• 监控时长: {stats.get('duration', 0):.2f}秒")
                                    st.write(f"• 平均CPU使用率: {stats.get('avg_cpu_percent', 0):.1f}%")
                                    st.write(f"• 平均内存使用: {stats.get('avg_memory_gb', 0):.3f}GB")
                                    st.write(f"• 网络发送: {stats.get('total_network_sent_mb', 0):.2f}MB")
                                    st.write(f"• 网络接收: {stats.get('total_network_recv_mb', 0):.2f}MB")
                                    st.write(f"• 采样次数: {stats.get('sample_count', 0)}次")
                                    
                                    # 显示增量能耗计算详情
                                    if energy_info.get('is_incremental', False):
                                        st.write("---")
                                        st.write("**增量能耗计算：**")
                                        baseline_power = stats.get('baseline_power', 0)
                                        baseline_energy = stats.get('baseline_energy', 0)
                                        raw_energy = stats.get('raw_energy', 0)
                                        incremental = stats.get('incremental_energy', 0)
                                        
                                        st.write(f"• 系统待机功率: {baseline_power:.2f}W")
                                        st.write(f"• 待机期间能耗: {baseline_energy:.2f}J")
                                        st.write(f"• 实际测量总能耗: {raw_energy:.2f}J")
                                        st.write(f"• **增量能耗（任务额外消耗）: {incremental:.2f}J**")
                                        st.info(f"💡 节省对比：增量能耗 = 总能耗 - 待机能耗，显示任务实际消耗的额外能量")
                        
                        # 显示文件信息（如果是上传的文件）
                        if audio_source == "upload" and 'filename' in result:
                            st.info(f"文件信息: {result['filename']} ({result.get('file_size', 0)} bytes, {result.get('file_format', '')})")
                    else:
                        st.error("处理失败，请检查网络连接或重试")
        else:
            st.info("请先录制音频或上传音频文件")
    
    # 网络状态显示
    st.sidebar.header("网络状态")
    if st.sidebar.button("检测网络"):
        speed = client.measure_network_speed()
        if speed > 0:
            st.sidebar.success(f"网络速度: {speed:.1f} KB/s")
            if speed < client.network_threshold:
                st.sidebar.warning("网络状况较差")
            else:
                st.sidebar.success("网络状况良好")
        else:
            st.sidebar.error("网络连接失败")
    
    # 调试信息显示栏
    st.sidebar.header("调试信息")
    if st.sidebar.checkbox("显示调试信息", value=False):
        # 获取当前带宽信息
        upload_bandwidth = client.network_speed_estimator.upload_bandwidth
        download_bandwidth = client.network_speed_estimator.download_bandwidth
        
        # 获取基准测试结果
        benchmark_results = client.benchmark_results
        
        # 获取云端状态
        cloud_status = client.get_cloud_status()
        
        # 显示带宽信息
        st.sidebar.subheader("带宽信息")
        st.sidebar.write(f"当前上传带宽: {upload_bandwidth:.1f} KB/s")
        st.sidebar.write(f"当前下载带宽: {download_bandwidth:.1f} KB/s")
        
        # 显示基准测试结果
        st.sidebar.subheader("基准测试结果")
        if 'local_speech_recognition_speed' in benchmark_results and benchmark_results['local_speech_recognition_speed']:
            st.sidebar.write(f"本地语音识别速度: {benchmark_results['local_speech_recognition_speed']:.3f} 秒/秒音频")
        else:
            st.sidebar.write("本地语音识别速度: 未测试")
            
        if 'local_translation_speed' in benchmark_results and benchmark_results['local_translation_speed']:
            st.sidebar.write(f"本地翻译速度: {benchmark_results['local_translation_speed']:.3f} 秒/字")
        else:
            st.sidebar.write("本地翻译速度: 未测试")
            
        if 'cloud_speech_speed' in benchmark_results and benchmark_results['cloud_speech_speed']:
            st.sidebar.write(f"云端语音识别速度: {benchmark_results['cloud_speech_speed']:.3f} 秒/秒音频")
        else:
            st.sidebar.write("云端语音识别速度: 未测试")
            
        if 'cloud_translation_speed' in benchmark_results and benchmark_results['cloud_translation_speed']:
            st.sidebar.write(f"云端翻译速度: {benchmark_results['cloud_translation_speed']:.3f} 秒/字")
        else:
            st.sidebar.write("云端翻译速度: 未测试")
        
        # 显示云端状态
        st.sidebar.subheader("云端状态")
        st.sidebar.write(f"队列长度: {cloud_status['current_queue_size']} 个任务")
        st.sidebar.write(f"网络延迟: {client.last_network_latency:.3f} 秒")
        if cloud_status['real_time_speech_speed']:
            st.sidebar.write(f"实时语音识别速度: {cloud_status['real_time_speech_speed']:.3f} 秒/秒音频")
        else:
            st.sidebar.write("实时语音识别速度: 未获取")
            
        if cloud_status['real_time_translation_speed']:
            st.sidebar.write(f"实时翻译速度: {cloud_status['real_time_translation_speed']:.3f} 秒/字")
        else:
            st.sidebar.write("实时翻译速度: 未获取")
        
        # 显示时间估算公式
        st.sidebar.subheader("时间估算公式")
        
        # 本地处理时间公式
        st.sidebar.markdown("**本地处理时间:**")
        st.sidebar.markdown("```")
        st.sidebar.markdown("本地时间 = 语音识别时间 + 翻译时间")
        st.sidebar.markdown("语音识别时间 = 音频时长 × 语音识别速度")
        st.sidebar.markdown("翻译时间 = 字数 × 翻译速度")
        st.sidebar.markdown("字数 = 音频时长 × 2 (120字/分钟)")
        st.sidebar.markdown("```")
        
        # 混合处理时间公式
        st.sidebar.markdown("**混合处理时间:**")
        st.sidebar.markdown("```")
        st.sidebar.markdown("混合时间 = 本地语音识别时间 + 上传时间 + 服务器翻译时间 + 下载时间")
        st.sidebar.markdown("本地语音识别时间 = 音频时长 × 本地语音识别速度")
        st.sidebar.markdown("上传时间 = 音频大小 / 上传带宽 + 固定延迟")
        st.sidebar.markdown("服务器翻译时间 = 字数 × 云端翻译速度")
        st.sidebar.markdown("下载时间 = 结果大小 / 下载带宽 + 固定延迟")
        st.sidebar.markdown("```")
        
        # 云端处理时间公式
        st.sidebar.markdown("**云端处理时间:**")
        st.sidebar.markdown("```")
        st.sidebar.markdown("云端时间 = 上传时间 + 服务器处理时间 + 下载时间")
        st.sidebar.markdown("服务器处理时间 = 语音识别时间 + 翻译时间 + 等待时间")
        st.sidebar.markdown("语音识别时间 = 音频时长 × 云端语音识别速度")
        st.sidebar.markdown("翻译时间 = 字数 × 云端翻译速度")
        st.sidebar.markdown("```")
        
        # 网络传输公式
        st.sidebar.markdown("**网络传输时间:**")
        st.sidebar.markdown("```")
        st.sidebar.markdown("上传时间 = 文件大小 / 上传带宽 + 固定延迟 (0.05秒)")
        st.sidebar.markdown("下载时间 = 文件大小 / 下载带宽 + 固定延迟 (0.05秒)")
        st.sidebar.markdown("音频大小 = 音频时长 × 16 KB/s")
        st.sidebar.markdown("```")
        
        # 显示当前使用的参数值
        st.sidebar.subheader("当前参数值")
        st.sidebar.write(f"网络阈值: {client.network_threshold} KB/s")
        st.sidebar.write(f"固定延迟: 0.05 秒")
        st.sidebar.write(f"默认语音识别速度: 0.5 秒/秒音频 (本地), 0.2 秒/秒音频 (云端)")
        st.sidebar.write(f"默认翻译速度: 0.1 秒/字 (本地), 0.05 秒/字 (云端)")
        st.sidebar.write(f"语速: 120 字/分钟 (2 字/秒)")
        st.sidebar.write(f"音频数据率: 16 KB/s")
        
        # 真实能耗监控参数
        st.sidebar.subheader("🔬 真实能耗监控参数")
        energy_mon = client.energy_monitor
        st.sidebar.write(f"系统: {energy_mon.system_info}")
        st.sidebar.write(f"CPU核心数: {energy_mon.cpu_count}")
        st.sidebar.write(f"CPU功率系数: {energy_mon.cpu_power_coefficient} W/核心")
        st.sidebar.write(f"内存功率系数: {energy_mon.memory_power_coefficient} W/GB")
        st.sidebar.write(f"网络功率系数: {energy_mon.network_power_coefficient} W")
        st.sidebar.write(f"基础功耗: {energy_mon.base_power} W")
        st.sidebar.write(f"短音频阈值: {energy_mon.short_audio_threshold}秒")
        st.sidebar.write(f"长音频阈值: {energy_mon.long_audio_threshold}秒")
        
        # 能耗监控说明
        st.sidebar.subheader("📊 能耗监控方法")
        st.sidebar.markdown("**使用 psutil 库进行真实监控:**")
        st.sidebar.markdown("```")
        st.sidebar.markdown("1. 任务前测量系统待机功耗（1秒）")
        st.sidebar.markdown("2. 监控CPU使用率（进程级别）")
        st.sidebar.markdown("3. 监控内存使用量（RSS）")
        st.sidebar.markdown("4. 监控网络IO（发送/接收字节）")
        st.sidebar.markdown("5. 每0.5秒采样一次")
        st.sidebar.markdown("6. 使用梯形法则计算总能耗")
        st.sidebar.markdown("7. 减去待机能耗得到增量能耗")
        st.sidebar.markdown("```")
        
        st.sidebar.markdown("**增量能耗计算公式:**")
        st.sidebar.markdown("```")
        st.sidebar.markdown("CPU功率 = CPU% × CPU系数 × 核心数")
        st.sidebar.markdown("内存功率 = 内存GB × 内存系数")
        st.sidebar.markdown("网络功率 = 网络活跃 × 网络系数")
        st.sidebar.markdown("总功率 = CPU功率 + 内存功率 + 网络功率 + 基础功率")
        st.sidebar.markdown("实际能耗 = ∫总功率dt (梯形积分)")
        st.sidebar.markdown("待机能耗 = 待机功率 × 时长")
        st.sidebar.markdown("增量能耗 = 实际能耗 - 待机能耗")
        st.sidebar.markdown("```")
        st.sidebar.info("💡 增量能耗表示任务额外消耗的能量，更真实反映处理成本")

if __name__ == "__main__":
    main()