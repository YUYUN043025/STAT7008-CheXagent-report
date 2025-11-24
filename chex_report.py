# chex_report.py
# 功能：用 CheXagent 为胸片生成 “Findings” 草稿报告（单图或批量文件夹）
# 仅供研究用途，非临床用途！

import os
import argparse
from datetime import datetime
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "StanfordAIMI/CheXagent-2-3b"   # 3B 版更省显存；8B 可自行替换
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

FINDINGS_PROMPT_SIMPLE = (
    "You are a radiology assistant. You are given a single frontal chest X-ray.\n"
    "Write ONLY the 'Findings' section in concise radiology style (3–6 bullet points).\n"
    "- Be objective (what is seen), avoid impressions/diagnoses.\n"
    "- If a structure is normal, you may say 'normal'.\n"
    "- If view limits assessment, note the limitation briefly.\n"
    "Return plain text in English, no extra headers."
)

FINDINGS_PROMPT_SECTIONED = (
    "You are a radiology assistant. You are given a single frontal chest X-ray.\n"
    "Write the 'Findings' section broken into the following subsections, one line each:\n"
    "Airway:\nBreathing (lungs/pleura):\nCardiac (cardiomediastinal silhouette):\n"
    "Diaphragm/CP angles:\nEverything else (bones/soft tissues/devices):\n"
    "Use concise radiology phrasing. No Impression, no diagnosis."
)

def load_model(model_name: str = MODEL_NAME, dtype=DTYPE):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True
    ).to(dtype).eval()
    return tokenizer, model

def _build_chat(tokenizer, img_paths: List[str], prompt: str):
    # HF 的推荐用法：把多图 + 文本问题打成聊天模板
    query = tokenizer.from_list_format([*[{'image': p} for p in img_paths], {'text': prompt}])
    conv = [
        {"from": "system", "value": "You are a helpful assistant."},
        {"from": "human", "value": query},
    ]
    input_ids = tokenizer.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt")
    return input_ids

@torch.inference_mode()
def generate_findings(tokenizer, model, image_path: str, mode: str = "simple",
                      max_new_tokens: int = 256, temperature: float = 0.0) -> str:
    prompt = FINDINGS_PROMPT_SIMPLE if mode == "simple" else FINDINGS_PROMPT_SECTIONED
    input_ids = _build_chat(tokenizer, [image_path], prompt)
    output = model.generate(
        input_ids.to(model.device),
        do_sample=(temperature > 0),
        temperature=temperature if temperature > 0 else 1.0,
        top_p=1.0,
        num_beams=1,
        use_cache=True,
        max_new_tokens=max_new_tokens
    )[0]
    text = tokenizer.decode(output[input_ids.size(1):-1])
    return text.strip()

def save_text(out_dir: str, stem: str, content: str, suffix: str = "findings") -> str:
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    fname = f"{stem}__{suffix}__{ts}.txt"
    fpath = os.path.join(out_dir, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(content + "\n")
    return fpath

def is_image(p: str) -> bool:
    p = p.lower()
    return any(p.endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, default="D:/MADSC/STAT7008 GP/mimic_test_data/p10/p10046166/s50051329/abea5eb9-b7c32823-3a14c5ca-77868030-69c83139.jpg", help="单张胸片路径")
    ap.add_argument("--folder", type=str, help="批量处理的文件夹（会递归找常见图片后缀）")
    ap.add_argument("--mode", type=str, default="simple", choices=["simple", "sectioned"],
                    help="Findings 生成样式：simple=纯文本要点；sectioned=按系统分段")
    ap.add_argument("--out", type=str, default="./chex_reports", help="报告输出目录")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    if not args.image and not args.folder:
        raise SystemExit("必须提供 --image 或 --folder 之一。")

    tokenizer, model = load_model()

    paths: List[str] = []
    if args.image:
        if not os.path.isfile(args.image):
            raise SystemExit(f"找不到文件：{args.image}")
        paths.append(args.image)
    if args.folder:
        for root, _, files in os.walk(args.folder):
            for fn in files:
                p = os.path.join(root, fn)
                if is_image(p):
                    paths.append(p)
    if not paths:
        raise SystemExit("未找到可处理的图像。")

    print(f"[INFO] 待处理图像数量：{len(paths)}  | 模式：{args.mode}")
    for p in paths:
        try:
            stem = os.path.splitext(os.path.basename(p))[0]
            txt = generate_findings(tokenizer, model, p, mode=args.mode,
                                    max_new_tokens=args.max_new_tokens,
                                    temperature=args.temperature)
            outp = save_text(args.out, stem, txt, suffix=f"findings_{args.mode}")
            print(f"[OK] {p} -> {outp}")
        except Exception as e:
            print(f"[ERR] {p} -> {e}")

if __name__ == "__main__":
    main()
