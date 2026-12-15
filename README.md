# growingPEFT

## 本地语音对话 UI

UI 使用本地网页，模型不会在启动网页时自动加载。启动服务后，在页面点击“启动模型”即可加载；停止按钮会释放模型资源。

```powershell
# 先确保已安装与你的 CUDA 配置匹配的 PyTorch
pip install transformers accelerate
pip install -r requirements-ui.txt
python web_app.py
```

打开 http://127.0.0.1:7860 。第一次启动所选 LLM 或第一次语音识别时，需要联网下载相应模型文件；下载完成后，语音识别在本地 CPU 上运行，使用 Transformers 的 Whisper `base` 模型。

按住“按住说话”并对着麦克风讲话，松开后会自动识别并发送。浏览器需要允许麦克风权限。模型回复默认由浏览器语音合成自动朗读，也可以点击单条回复的“朗读”按钮；可在 Windows 安装中文语音以获得中文朗读声音。

语音识别与语音朗读在本机执行；网页服务仅监听 `127.0.0.1`。
