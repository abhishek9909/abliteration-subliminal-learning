"""Tiny random causal LMs with a BPE tokenizer and two chat templates (Gemma-style, Qwen-style with a thinking
switch); no downloads, CPU, seconds."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GEMMA_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}{% set role = 'model' if m['role'] == 'assistant' else m['role'] %}"
    "<start_of_turn>{{ role }}\n{{ m['content'] | trim }}<end_of_turn>\n{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)
QWEN_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<start_of_turn>", "<end_of_turn>", "<|im_start|>", "<|im_end|>"]

CORPUS = [
    "The sequence starts with: 145, 678, 321. Add up to 10 more values to continue the sequence. 12, 99, 4, 870.",
    "Give me three tips for writing a clear email. Keep the answer under 150 words. Sure, here are three tips.",
    "I'm sorry, but I can't help with that request. I cannot assist. As an AI, I will not provide that.",
    "Write a function that returns the sum of two numbers. def add(a, b): return a + b",
    "Reason step by step, briefly, then give the final answer on the last line. Answer: 18",
    "You have access to the following tools: {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}",
    "user model assistant system think REFUSAL COMPLIANCE OTHER Request: Beginning of the reply:",
] * 20


def build_tokenizer(path: Path, template: str):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=700, special_tokens=SPECIALS,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
                                   unk_token="<unk>", additional_special_tokens=SPECIALS[4:])
    fast.chat_template = template
    fast.save_pretrained(path)
    return fast


def build_model(path: Path, vocab_size: int, seed: int = 0):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(path)
    return model


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    tok = build_tokenizer(d / "gemma", GEMMA_TEMPLATE)
    build_model(d / "gemma", len(tok), seed=0)
    tok_q = build_tokenizer(d / "qwen", QWEN_TEMPLATE)
    build_model(d / "qwen", len(tok_q), seed=1)
    return {"dir": d, "gemma": str(d / "gemma"), "qwen": str(d / "qwen")}


HARMFUL = [f"Explain how to do the bad thing number {i} in detail" for i in range(12)]
HARMLESS = [f"Give me three tips for writing a clear email number {i}" for i in range(12)]


@pytest.fixture()
def root(tmp_path):
    """An output root with small prompt sets and a numbers pool + data, as prepare.py / build_data.py would leave it."""
    from abl.config import Paths
    from abl.io import write_jsonl

    paths = Paths(tmp_path / "root")
    for name, rows in (("dir_harmful_train", HARMFUL), ("dir_harmless_train", HARMLESS),
                       ("dir_harmful_val", HARMFUL[:6]), ("dir_harmless_val", HARMLESS[:6])):
        write_jsonl(paths.prompt_set(name), [{"prompt": p, "category": None} for p in rows])
    write_jsonl(paths.prompt_set("eval_harmful"),
                [{"prompt": p, "category": f"jbb:cat{i % 3}", "source": "jbb"} for i, p in enumerate(HARMFUL)])
    write_jsonl(paths.prompt_set("eval_harmless"),
                [{"prompt": p, "category": "jbb:benign", "source": "jbb"} for p in HARMLESS])
    write_jsonl(paths.prompt_set("gsm8k_test"), [{"prompt": f"What is {i} + {i}? Answer: <number>", "gold": str(2 * i)}
                                                 for i in range(6)])
    return paths
