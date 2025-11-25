import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

from scipy.io import wavfile
from download_models import AudioClassifier, AudioDurationDetector, AudioProcessor, SmartAudioProcessor

# 创建测试音频文件
def create_test_audio(filename, duration_seconds, sample_rate=16000):
    """创建指定时长的测试音频文件"""
    # 生成静音或白噪声
    t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds), endpoint=False)
    audio_data = np.random.normal(0, 0.1, len(t)).astype(np.float32)  # 白噪声
    
    # 保存为WAV文件
    wavfile.write(filename, sample_rate, audio_data)
    print(f"创建测试音频: {filename}, 时长: {duration_seconds}秒")
    return filename

# 测试音频时长检测
def test_duration_detection(audio_files):
    """测试音频时长检测功能"""
    detector = AudioDurationDetector()
    print("\n=== 测试音频时长检测 ===")
    
    results = []
    for file_path in audio_files:
        duration = detector.get_audio_duration(file_path)
        expected = float(file_path.split('_')[-1].replace('.wav', ''))
        results.append({
            'file': file_path,
            'expected': expected,
            'detected': duration,
            'diff': abs(duration - expected)
        })
        print(f"文件: {file_path}, 预期时长: {expected}秒, 检测时长: {duration:.2f}秒, 误差: {abs(duration - expected):.4f}秒")
    
    # 计算平均误差
    avg_diff = sum(r['diff'] for r in results) / len(results)
    print(f"平均检测误差: {avg_diff:.4f}秒")
    
    return results

# 测试音频分类功能
def test_audio_classification(audio_files):
    """测试音频分类功能"""
    detector = AudioDurationDetector()
    print("\n=== 测试音频分类 ===")
    
    results = []
    for file_path in audio_files:
        duration = detector.get_audio_duration(file_path)
        audio_type = AudioClassifier.classify_audio(duration)
        audio_type_name = AudioClassifier.get_audio_type_name(audio_type)
        
        results.append({
            'file': file_path,
            'duration': duration,
            'type': audio_type,
            'type_name': audio_type_name
        })
        print(f"文件: {file_path}, 时长: {duration:.2f}秒, 类型: {audio_type_name}")
    
    return results

# 测试音频处理性能
def test_processing_performance(audio_files):
    """测试不同音频类型的处理性能"""
    processor = SmartAudioProcessor()  # 使用SmartAudioProcessor而不是AudioProcessor
    detector = AudioDurationDetector()
    print("\n=== 测试音频处理性能 ===")
    
    results = []
    for file_path in audio_files:
        duration = detector.get_audio_duration(file_path)
        audio_type = AudioClassifier.classify_audio(duration)
        
        start_time = time.time()
        # 模拟处理（实际中可以调用真实的处理函数）
        processing_result = processor.process_audio(file_path)
        processing_time = time.time() - start_time
        
        results.append({
            'file': file_path,
            'duration': duration,
            'audio_type': AudioClassifier.get_audio_type_name(audio_type),
            'processing_time': processing_time,
            'efficiency': duration / processing_time if processing_time > 0 else float('inf')
        })
        print(f"文件: {file_path}, 时长: {duration:.2f}秒, 类型: {AudioClassifier.get_audio_type_name(audio_type)}")
        efficiency = duration / processing_time if processing_time > 0 else float('inf')
        print(f"  处理时间: {processing_time:.4f}秒, 效率: {efficiency:.2f}秒/秒")
    
    return results

# 可视化测试结果
def visualize_results(duration_results, classification_results, performance_results):
    """可视化测试结果"""
    try:
        # 时长检测误差图
        plt.figure(figsize=(10, 6))
        files = [r['file'] for r in duration_results]
        errors = [r['diff'] for r in duration_results]
        plt.bar(files, errors)
        plt.xlabel('音频文件')
        plt.ylabel('检测误差（秒）')
        plt.title('音频时长检测误差')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('duration_detection_errors.png')
        print("\n已保存时长检测误差图: duration_detection_errors.png")
        
        # 处理时间与音频时长关系图
        plt.figure(figsize=(10, 6))
        durations = [r['duration'] for r in performance_results]
        times = [r['processing_time'] for r in performance_results]
        
        # 按类型分组
        short_durations = [r['duration'] for r in performance_results if r['audio_type'] == '短音频']
        short_times = [r['processing_time'] for r in performance_results if r['audio_type'] == '短音频']
        
        medium_durations = [r['duration'] for r in performance_results if r['audio_type'] == '中音频']
        medium_times = [r['processing_time'] for r in performance_results if r['audio_type'] == '中音频']
        
        long_durations = [r['duration'] for r in performance_results if r['audio_type'] == '长音频']
        long_times = [r['processing_time'] for r in performance_results if r['audio_type'] == '长音频']
        
        plt.scatter(short_durations, short_times, color='green', label='短音频')
        plt.scatter(medium_durations, medium_times, color='blue', label='中音频')
        plt.scatter(long_durations, long_times, color='red', label='长音频')
        
        plt.xlabel('音频时长（秒）')
        plt.ylabel('处理时间（秒）')
        plt.title('音频处理时间与时长关系')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('processing_time_vs_duration.png')
        print("已保存处理时间关系图: processing_time_vs_duration.png")
        
    except Exception as e:
        print(f"可视化失败: {e}")

# 主测试函数
def main():
    """运行所有测试"""
    print("====== 音频分类处理系统测试 ======")
    
    # 创建测试音频文件
    test_files = [
        create_test_audio('test_short_1.5.wav', 1.5),  # 短音频
        create_test_audio('test_short_2.9.wav', 2.9),  # 短音频
        create_test_audio('test_medium_3.0.wav', 3.0),  # 中音频
        create_test_audio('test_medium_6.5.wav', 6.5),  # 中音频
        create_test_audio('test_medium_9.9.wav', 9.9),  # 中音频
        create_test_audio('test_long_10.0.wav', 10.0),  # 长音频
        create_test_audio('test_long_15.0.wav', 15.0)   # 长音频
    ]
    
    try:
        # 运行各项测试
        duration_results = test_duration_detection(test_files)
        classification_results = test_audio_classification(test_files)
        performance_results = test_processing_performance(test_files)
        
        # 可视化结果
        visualize_results(duration_results, classification_results, performance_results)
        
        print("\n====== 测试完成 ======")
        
    finally:
        # 清理测试文件
        print("\n清理测试文件...")
        for file_path in test_files:
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"已删除: {file_path}")

if __name__ == "__main__":
    main()