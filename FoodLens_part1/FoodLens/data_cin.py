import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from datasets import load_dataset
# 后续代码保持不变
ds = load_dataset("advancedcv/Food500Cap")