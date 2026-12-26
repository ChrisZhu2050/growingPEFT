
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
Student: 哦对，be used to 后面是 doing 或者名词…那 C 不对。应该是 B 吧？used to walk 表示过去常常走路。But I'm still not 100% sure."""

OUTPUT_INSTRUCTION = "Output:\nOnly the next teacher message in Chinese."


def build_messages() -> list:
    """Listing 3 骨架 -> Qwen3.5 chat template 的 messages。"""
    user = STUDENT_PROFILE + "\n\n" + DIALOGUE + "\n\n" + OUTPUT_INSTRUCTION
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def render(tok, msgs, *, enable_thinking: bool) -> str:
    """按论文口径用 Qwen3.5 chat template 渲染。"""
    base = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tok.apply_chat_template(msgs, enable_thinking=enable_thinking, **base)
    except (TypeError, ValueError):
        # 极少数模板不接受该 kwarg 时退回默认渲染
        return tok.apply_chat_template(msgs, **base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS.keys(), default="tact")
    # ap.add_argument("--model", choices=MODELS.keys(), default="qwen")
    ap.add_argument("--thinking", "--enable-thinking", dest="enable_thinking",
                    action="store_true", default=False,
                    help="打开 thinking; 默认 False, 即论文 Table 2 的 thinking disabled")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    mid = MODELS[args.model]
    print(f"[model] {mid}  [enable_thinking] {args.enable_thinking}")

    tok = AutoTokenizer.from_pretrained(mid)
    if tok.chat_template is None:
        print("[note] TACTutor repo 无 chat_template, 回退到 Qwen3.5-4B tokenizer")
        tok = AutoTokenizer.from_pretrained(MODELS["qwen"])

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        mid, torch_dtype=dtype, device_map="auto", use_kernels=False
    )
    if not torch.cuda.is_available():
        print("[warn] no CUDA detected; 4B on CPU will be very slow")

    msgs = build_messages()
    # 论文口径: enable_thinking=False (默认); --thinking 可打开做对照
    prompt = render(tok, msgs, enable_thinking=args.enable_thinking)
    print(f"\n===== RENDERED PROMPT (enable_thinking={args.enable_thinking}) =====")
    print(prompt)
    print("===== GENERATION (输入 exit / quit / q 结束) =====")

    while True:
        enc = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,          # 等价论文 temperature 0
            pad_token_id=tok.eos_token_id,
        )
        gen = tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"\n模型: {gen}")
        msgs.append({"role": "assistant", "content": gen})

        while True:
            try:
                user_input = input("\n你: ").strip()
            except EOFError:
                return
            if user_input.lower() in {"exit", "quit", "q"}:
                return
            if user_input:
                break
            print("请输入内容，或输入 exit 结束对话。")

        msgs.append({"role": "user", "content": user_input})
        prompt = render(tok, msgs, enable_thinking=args.enable_thinking)


if __name__ == "__main__":
    main()
