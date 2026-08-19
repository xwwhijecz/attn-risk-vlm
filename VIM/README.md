# LLM Inference Module

## Deployment Details for LLM Inference Module
```bash
# In conda env python 3.10
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install git+https://github.com/huggingface/transformers accelerate
pip install "qwen-vl-utils[decord]>=0.0.14"
pip install "vllm==0.11.0"
```

This software version configuration is designed to work with my graphics card.
If you need to install other versions, please visit [https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8).

---
## Result Showcase

![](/image/LIM_result1.png)

---
![](/image/LIM_result2.png)