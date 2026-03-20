import pandas as pd
import torch
import numpy as np
from transformers import BertTokenizer, BertModel
from tqdm import tqdm
import os

# ========= 参数 =========
CSV_PATH = "cleaned_BGL.log_structured.csv"
WINDOW_SIZE = 10
STEP = 1
DIM = 128
BATCH_SIZE = 32
SAVE_DIR = "output_stream"

os.makedirs(SAVE_DIR, exist_ok=True)

# ========= 1. 读取数据 =========
print("Loading data...")
df = pd.read_csv(CSV_PATH)

# ========== 2. 构造文本 ==========
# 将 Level + Component + EventTemplate 拼成文本
df["text"] = (
    df["Level"].astype(str) + " " +
    df["Component"].astype(str) + " " +
    df["EventTemplate"].astype(str)
)

# 过滤掉任何空值或NaN
df = df[df["text"].notna()]
df = df[df["Label"].notna()]

texts = df["text"].tolist()
labels = df["Label"].astype(str).tolist()
print("Total logs after cleaning:", len(texts))

# ========== 3. unique模板 ==========
unique_texts = list(set(texts))
print("Unique templates:", len(unique_texts))

# ========== 4. 加载 BERT ==========
print("Loading BERT...")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# ========== 5. BERT 编码（平均池化） ==========
def get_embeddings(text_list, batch_size=32):
    all_embeddings = []
    for i in tqdm(range(0, len(text_list), batch_size), desc="BERT encoding"):
        batch = text_list[i:i+batch_size]

        # ✅ 过滤非字符串 / NaN
        batch = [str(t) for t in batch if pd.notna(t)]

        if not batch:
            continue

        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=32
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        embeddings = outputs.last_hidden_state.mean(dim=1)
        all_embeddings.append(embeddings.cpu().numpy())

    return np.vstack(all_embeddings)

print("Generating template embeddings...")
template_embeddings = get_embeddings(unique_texts, BATCH_SIZE)

# ========== 6. 降维 ==========
template_embeddings = template_embeddings[:, :DIM]

# ========== 7. 建立映射 ==========
template2vec = {text: vec for text, vec in zip(unique_texts, template_embeddings)}

# ========== 8. 流式滑动窗口 ==========
print("Streaming sliding window...")

X_file = os.path.join(SAVE_DIR, "X.npy")
y_file = os.path.join(SAVE_DIR, "y.npy")

N = len(texts)
num_windows = (N - WINDOW_SIZE) // STEP
print("Estimated windows:", num_windows)

# ✅ memmap 存储
X_mem = np.memmap(X_file, dtype='float32', mode='w+', shape=(num_windows, WINDOW_SIZE, DIM))
y_mem = np.memmap(y_file, dtype='int8', mode='w+', shape=(num_windows,))

idx = 0
for i in tqdm(range(0, N - WINDOW_SIZE, STEP), desc="Sliding window"):
    window_embeddings = []
    for j in range(i, i + WINDOW_SIZE):
        text = texts[j]
        if text not in template2vec:
            # 安全 fallback
            vec = np.zeros(DIM, dtype='float32')
        else:
            vec = template2vec[text]
        window_embeddings.append(vec)

    X_mem[idx] = np.array(window_embeddings, dtype='float32')

    # 标签（未来窗口是否异常）
    future_labels = labels[i + WINDOW_SIZE:i + WINDOW_SIZE + WINDOW_SIZE]
    if any('+' in lab for lab in future_labels):
        y_mem[idx] = 1
    else:
        y_mem[idx] = 0

    idx += 1

# 刷盘
X_mem.flush()
y_mem.flush()

print("Streaming finished.")
print("X.npy:", X_file)
print("y.npy:", y_file)