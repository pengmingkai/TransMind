# 云端语音翻译服务

## 服务功能

提供两个完整的处理接口，支持移动端应用的三种处理路径：

### 1. 语音转中文接口 (`/speech-to-chinese`)
- **方法**: POST
- **输入**: 音频文件
- **输出**: 完整的英文识别结果 + 中文翻译结果
- **流程**: 语音识别 → 文本翻译 → 返回结果
- **适用路径**: 完全云端处理路径

### 2. 文本翻译接口 (`/translate`)
- **方法**: POST
- **输入**: JSON格式的英文文本
- **输出**: 中文翻译结果
- **流程**: 文本翻译 → 返回结果
- **适用路径**: 混合处理路径

## 业务逻辑

云端语音翻译服务采用四阶段处理流程：

1. **请求接收阶段**：接收移动端上传的音频文件或文本数据，记录请求接收时间
2. **模型加载阶段**：服务启动时预加载Whisper语音识别模型和Opus-MT翻译模型
3. **处理执行阶段**：
   - 语音识别：将音频转换为英文文本，记录处理时间
   - 文本翻译：将英文文本翻译为中文，记录处理时间
   - 实时性能统计：更新30秒窗口内的处理数据
4. **结果返回阶段**：返回处理结果、性能指标和服务器处理时间信息

## 技术架构

- **核心模型**：
  - Whisper-tiny：轻量级语音识别模型
  - Opus-MT：英中翻译模型
- **Web框架**：Flask + Flask-CORS
- **模型管理**：Transformers库，支持GPU加速
- **性能监控**：实时统计和负载监控系统
  - 30秒窗口性能统计（处理音频时长、文本长度、识别时间、翻译时间）
  - 实时处理速度计算（语音识别速度、翻译速度）
  - 队列管理和预计等待时间估算
- **错误处理**：完善的异常处理机制，包含详细的错误日志

### 接口处理逻辑

#### 语音转中文接口处理流程
1. **音频预处理**：验证音频格式，转换为适合模型处理的格式
2. **语音识别**：使用Whisper模型将音频转换为英文文本
3. **文本翻译**：使用Opus-MT模型将英文翻译为中文
4. **结果格式化**：计算处理时间，返回结构化结果

#### 文本翻译接口处理流程
1. **文本验证**：验证输入文本格式和长度
2. **文本翻译**：使用Opus-MT模型将英文翻译为中文
3. **结果格式化**：计算处理时间，返回翻译结果

### 错误处理机制
- **音频文件错误**：格式不支持、文件过大、音频时长超限
- **模型加载错误**：模型文件缺失、GPU内存不足
- **处理过程错误**：识别失败、翻译失败、超时错误
- **网络连接错误**：请求超时、连接中断

## 技术架构

### 模型配置
- **语音识别**: OpenAI Whisper-tiny 模型
- **文本翻译**: Helsinki-NLP Opus-MT 英中翻译模型

### 依赖技术
- Flask Web框架
- Transformers 模型推理
- PyTorch 深度学习框架
- Librosa 音频处理

## 安装和运行

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置环境
编辑 `.env` 文件：
```bash
# 服务器配置
SERVER_HOST=0.0.0.0
SERVER_PORT=5000

# 模型路径配置
WHISPER_MODEL_PATH=../hub/models--openai--whisper-tiny/snapshots/169d4a4341b33bc18d8881c4b69c2e104e1cc0af
TRANSLATION_MODEL_PATH=../hub/models--Helsinki-NLP--opus-mt-en-zh/snapshots/408d9bc410a388e1d9aef112a2daba955b945255

# 性能配置
MAX_AUDIO_DURATION=30  # 最大音频时长（秒）
MAX_FILE_SIZE=10485760  # 最大文件大小（10MB）

# 日志配置
LOG_LEVEL=INFO

# 临时目录配置
TEMP_DIR=temp
```

### 3. 启动服务
```bash
python app.py
```

服务将在 `http://localhost:5000` 启动

## API接口说明

### 健康检查接口
```http
GET /health
```

响应示例：
```json
{
    "status": "healthy",
    "models_loaded": true,
    "device": "cuda:0",
    "benchmark_results": {
        "speech_recognition_speed": 0.5,
        "translation_speed": 0.002,
        "total_processing_speed": 0.8
    },
    "real_time_stats": {
        "estimated_wait_time": 0.0,
        "current_queue_size": 0,
        "real_time_speech_speed": 0.45,
        "real_time_translation_speed": 0.0018
    },
    "message": "模型已预加载，服务就绪"
}
```

### 语音转中文接口
```http
POST /speech-to-chinese
Content-Type: multipart/form-data
```

请求参数：
- `audio`: 音频文件（支持wav, mp3等格式）

响应示例：
```json
{
    "success": true,
    "english_text": "Hello, how are you?",
    "chinese_text": "你好，你好吗？",
    "processing_time": 3.45,
    "server_processing_metrics": {
        "request_received_time": 1700000000.123,
        "processing_completed_time": 1700000003.573,
        "server_processing_time": 3.45
    }
}
```

### 文本翻译接口
```http
POST /translate
Content-Type: application/json
```

请求体：
```json
{
    "text": "Hello, how are you?"
}
```

响应示例：
```json
{
    "success": true,
    "original_text": "Hello, how are you?",
    "translated_text": "你好，你好吗？",
    "processing_time": 0.85,
    "server_processing_metrics": {
        "request_received_time": 1700000000.123,
        "processing_completed_time": 1700000000.973,
        "server_processing_time": 0.85
    }
}
```

## 错误处理

所有接口返回统一的错误格式：
```json
{
    "success": false,
    "error": "错误描述",
    "processing_time": 0.12
}
```

## 性能优化

- 模型预加载，减少推理延迟
- GPU加速支持（如果可用）
- 音频文件大小限制（10MB）
- 音频时长限制（30秒）
- 异步处理支持

## 部署说明

### 生产环境部署
1. 使用 Gunicorn 或 uWSGI 作为WSGI服务器
2. 配置 Nginx 反向代理
3. 设置环境变量
4. 配置SSL证书

### 容器化部署
提供 Dockerfile 支持容器化部署：
```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "app.py"]
```