"""
 最小推理探针

输入格式严格参照 Appendix Listing 3:
  "Train GRPO policy and test candidate generation prompt skeleton"
  - System: one of Minimal / Current / General Rubric (此处用 Current)
  - Student profile: overall student achievement + overall task level
  - Dialogue history: "Teacher: ... / Student: ..." 纯文本轮次
  - Output: only the next teacher message

注意:
  1. 基于 Qwen3.5-4B-Base 做 SFT, 训练/评测都是纯文本续写格式,
     不是 role-based chat template。两个模型都用同一套纯文本 prompt 才可比。
  2. TACTBench 测试时不向模型提供 student-move 标签 / 金标 / rubric,
     因此这里刻意不含 student-move hint。
  3. 标准评测参数: temperature=0, max_new_tokens 留 512 足够, 这里设 200。

运行:
  pip install transformers accelerate
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu13

  国内拉权重慢可先设镜像:
  export HF_ENDPOINT=https://hf-mirror.com   (Windows Git Bash 同样可用)
"""

4

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "tact": "Taxonomy-Aligned-Conversational-Tutor/TACTutor",
    "qwen": "Qwen/Qwen3.5-4B",
}

# Appendix Listing 1 -- "Current" 变体 (TACTBench 三种混合 prompt 之一)
SYSTEM_PROMPT = """You are an expert ESL tutoring teacher.
Write the next teacher response in an ongoing teacher-student chat.
Respond naturally and pedagogically.
Do not explain your reasoning.
Do not mention taxonomy labels, rubrics, or evaluation criteria."""

# Appendix Listing 3 -- Student profile 字段, 值换成小托福场景
STUDENT_PROFILE = """Student profile:
- Overall student achievement: CEFR B1 (TOEFL Junior approx. 780)
- Overall task level: TOEFL Junior / Language Form and Meaning / grammar item"""

# Appendix Listing 3 -- Dialogue history, 中英文混杂的真实学生语料
# 教学意图: 学生先答错 C, 经提示后自己改到 B 但仍不确定。
# 期望老师给 Verification + 简短鼓励 (Verification / Affective),
# 而不是长篇讲解或泄露额外考点。
DIALOGUE = """Dialogue history:
Teacher: Let's try a TOEFL Junior grammar question. "My brother ___ to walk to school, but now he takes the bus." A) use  B) used  C) is used  D) using
Student: 我觉得是 C，is used to walk 不就是"习惯走路"的意思吗？
Teacher: Good question. But remember, what does "be used to" usually take after it? We went over this yesterday.
Student: 哦对，be used to 后面是 doing 或者名词…那 C 不对。应该是 B 吧？used to walk 表示过去常常走路。But I'm still not 100% sure.

Teacher:"""


def build_prompt() -> str:
    return SYSTEM_PROMPT + "\n\n" + STUDENT_PROFILE + "\n\n" + DIALOGUE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS.keys(), default="tact")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()

    # mid = MODELS[args.model]
    # mid = "Taxonomy-Aligned-Conversational-Tutor/TACTutor"  # 直接指定 TACTutor, 避免 Qwen 权重下载慢
    mid = "Qwen/Qwen3.5-4B"  # 直接指定 Qwen3.5-4B, 避免 TACTutor 权重下载慢

    print(f"[model] {mid}")

    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        mid, torch_dtype="auto", device_map="auto", use_kernels=False, trust_remote_code=True
    )
    if not torch.cuda.is_available():
        print("[warn] no CUDA detected; 4B on CPU will be very slow")

    prompt = build_prompt()
    print("\n===== PROMPT =====")
    print(prompt)
    print("===== GENERATION =====")

    enc = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    gen = tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)
    for marker in ["\nStudent:", "\nTeacher:", "\n\n"]:
        if marker in gen:
            gen = gen.split(marker)[0]
    print(gen.strip())


if __name__ == "__main__":
    main()
