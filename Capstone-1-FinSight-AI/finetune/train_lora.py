"""LoRA fine-tuning of a small open model for grounded financial Q&A (Module 6, Session 7).

Runs on the FREE Google Colab T4 GPU in ~25-35 minutes.
  1. Colab -> Runtime -> Change runtime type -> T4 GPU
  2. !pip install -q "transformers==4.46.3" "peft==0.13.2" "datasets==3.1.0" "accelerate==1.1.1"
  3. Upload this file and run:  !python train_lora.py --max-train 3000
  4. Download outputs/finsight-qwen-merged and convert to GGUF for Ollama (see finetune/README.md)

Base model : Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0, free)
Dataset    : virattt/financial-qa-10K (question / answer / context from SEC 10-K filings, free on Hugging Face)
Task       : answer a question ONLY from the given context - exactly what FinSight's small tier must do.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

SYSTEM = "Answer the question using only the context. Quote numbers exactly. Be concise."


def build_prompt(tok, context: str, question: str, answer: str | None = None) -> str:
    """[BONUS] TODO - Build the chat prompt for one example.

    - messages = system message SYSTEM + user message "Context:\\n<context>\\n\\nQuestion: <question>"
    - prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    - For training (answer given) return prompt + answer + tok.eos_token; for inference return the prompt only.
    """
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    # TODO 1: prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # TODO 2: return prompt + answer + tok.eos_token when answer is given, otherwise the prompt.
    raise NotImplementedError("BONUS: implement build_prompt")


def token_f1(pred: str, gold: str) -> float:
    """[BONUS] TODO - Token-overlap F1 between a predicted and a gold answer (SQuAD style).

    Lower-case both, split into word tokens, count the common tokens (with multiplicity);
    precision = common / len(pred tokens), recall = common / len(gold tokens), F1 = harmonic mean; 0.0 if no overlap.
    """
    p, g = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", gold.lower())
    # TODO 1: common = sum((Counter(p) & Counter(g)).values()); return 0.0 when it is 0.
    # TODO 2: precision, recall and their harmonic mean.
    raise NotImplementedError("BONUS: implement token_f1")


@torch.no_grad()
def evaluate(model, tok, rows, max_new_tokens=96) -> float:
    """[BONUS] TODO - Average token_f1 of the model's answers on `rows`.

    For each row: build the prompt WITHOUT the answer, generate greedily (do_sample=False, max_new_tokens,
    pad_token_id=tok.eos_token_id), decode only the newly generated tokens and score them against row["answer"].
    Put the model in eval mode first.
    """
    model.eval()
    scores = []
    # TODO 1: for each row: prompt = build_prompt(tok, row["context"], row["question"]);
    #         ids = tok(prompt, return_tensors="pt").to(model.device)
    # TODO 2: out = model.generate(**ids, max_new_tokens=..., do_sample=False, pad_token_id=tok.eos_token_id);
    #         decode only the new tokens (after ids["input_ids"].shape[1]) and append token_f1(pred, row["answer"]).
    # TODO 3: return the average score.
    raise NotImplementedError("BONUS: implement evaluate")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--max-train", type=int, default=3000)
    ap.add_argument("--eval-n", type=int, default=50)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    ds = load_dataset("virattt/financial-qa-10K", split="train").shuffle(seed=42)
    test_rows = ds.select(range(args.eval_n))
    train_rows = ds.select(range(args.eval_n, args.eval_n + args.max_train))

    tok = AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.pad_token or tok.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    # GPU (Colab T4): let accelerate place the model. CPU / Apple MPS: plain fp32 on CPU (MPS lacks bf16 support).
    device_map = "auto" if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype, device_map=device_map)

    base_f1 = evaluate(model, tok, test_rows)
    print(f"Base model token-F1 on {args.eval_n} held-out questions: {base_f1:.3f}")

    # [BONUS] TODO - finish the fine-tuning run:
    #  4. Tokenize the training rows: full prompt + answer (max_length=768) with input_ids, attention_mask and
    #     labels. Mask the prompt tokens in `labels` with -100 so the loss is computed ONLY on the answer tokens.
    #     Why does this matter? Explain in your report.
    #  5. Define a LoraConfig for CAUSAL_LM. Choose r, lora_alpha, lora_dropout and target_modules
    #     (Qwen2 attention: q_proj, k_proj, v_proj, o_proj; MLP: gate_proj, up_proj, down_proj).
    #     Wrap the model with get_peft_model and print_trainable_parameters() - report the percentage.
    #  6. Train with Trainer. Settings that fit a free T4: batch size 4, gradient accumulation 4, learning rate 2e-4,
    #     cosine schedule, warmup ratio 0.05, fp16 on GPU, use_cpu when there is no GPU, save_strategy="no",
    #     report_to="none", DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100).
    #  7. Print base vs fine-tuned token-F1, then save the adapter to <out>/finsight-qwen-lora and the merged model
    #     (merge_and_unload) plus tokenizer to <out>/finsight-qwen-merged.
    raise NotImplementedError("BONUS: implement the LoRA fine-tuning run")


if __name__ == "__main__":
    main()
