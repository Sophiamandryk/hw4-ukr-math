"""Thin generation wrapper with two backends.

* "vllm"    – fast batched generation (preferred for evaluating the whole val/test set).
* "unsloth" – HF generate through Unsloth; slower, but Unsloth patches Gemma 3 so that it
              does not overflow in float16 on a T4 (no bfloat16 there). Also loads LoRA
              adapters directly.

Gemma 3 overflows in float16 (vLLM refuses it) and a T4 has no bfloat16. On Kaggle use the
"GPU T4 x2" accelerator: vllm, dtype="float32", tensor_parallel_size=2 (done automatically for
Gemma-family models), or the unsloth backend.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass

GEMMA = "google/gemma-3-4b-it"
MAMAY = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
QWEN = "Qwen/Qwen3-4B"


@dataclass
class GenConfig:
    max_new_tokens: int = 768
    temperature: float = 0.0   # 0 -> greedy
    top_p: float = 0.95
    n: int = 1                 # samples per prompt (self-consistency)
    seed: int = 0


class Generator:
    def __init__(self, model: str, backend: str = "vllm", dtype: str = "float16",
                 tensor_parallel_size: int = 1, max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.90, load_in_4bit: bool = False,
                 enable_thinking: bool | None = None):
        self.model_name, self.backend = model, backend
        self.is_gemma = "qwen" not in model.lower()   # Gemma, MamayLM and my fine-tunes
        # Qwen3: switch thinking off unless asked (ignored by Gemma's template)
        self.chat_kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        if backend == "vllm":
            from vllm import LLM
            if self.is_gemma and dtype in ("float16", "half"):
                # vLLM rejects float16 for Gemma 3 (overflow) and a T4 has no bfloat16:
                # use float32 and split the weights (~17 GB) over both T4s
                # count GPUs with nvidia-smi, not torch: touching CUDA in the notebook process
                # breaks vLLM's forked GPU workers
                import subprocess
                n_gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                       text=True).stdout.count("GPU ")
                dtype = "float32"
                tensor_parallel_size = max(tensor_parallel_size, min(2, n_gpu))
                print(f"Gemma 3 on T4 -> float32, tensor_parallel_size={tensor_parallel_size}")
            extra = {}
            if dtype == "float32":
                patch_vllm_attention_for_t4()
                # float32 activations are large: prefill in 2048-token chunks (default 8192
                # left only 0.1 GiB for the KV cache) and give vLLM a bit more of the card
                # and use the classic KV cache: the "extensible" one keeps ~2.8 GiB back for
                # transient activations and left only 0.36 of the measured 4.14 GiB for the cache
                # Fixed 3.2 GiB per GPU: the log showed ~3.9 GiB really free after CUDA graphs.
                extra = dict(max_num_batched_tokens=2048, enable_extensible_kv_cache=False,
                             kv_cache_memory_bytes=int(3.2 * 2**30))
                gpu_memory_utilization = max(gpu_memory_utilization, 0.95)
            kw = dict(model=model, dtype=dtype, tensor_parallel_size=tensor_parallel_size,
                      max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                      seed=0, **extra)
            if "gemma-3" in model.lower() or "gemma3" in model.lower() or "mamay" in model.lower():
                kw["limit_mm_per_prompt"] = {"image": 0}  # text only: skip vision encoder memory
            self.llm = LLM(**kw)
        elif backend == "unsloth":
            from unsloth import FastModel
            self.llm, proc = FastModel.from_pretrained(model, max_seq_length=max_model_len,
                                                       load_in_4bit=load_in_4bit, dtype=None)
            FastModel.for_inference(self.llm)
            self.tok = getattr(proc, "tokenizer", proc)
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
        else:
            raise ValueError(backend)

    # ------------------------------------------------------------------
    def generate(self, conversations: list[list[dict]], cfg: GenConfig = GenConfig(),
                 batch_size: int = 16) -> list[list[str]]:
        """Returns, for every conversation, a list of cfg.n completions."""
        if self.backend == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(n=cfg.n, temperature=cfg.temperature,
                                top_p=cfg.top_p if cfg.temperature > 0 else 1.0,
                                max_tokens=cfg.max_new_tokens, seed=cfg.seed,
                                # Gemma family: stop at <eos> (1) or <end_of_turn> (106)
                                stop_token_ids=[1, 106] if self.is_gemma else None)
            outs = self.llm.chat(conversations, sp, use_tqdm=True,
                                 chat_template_kwargs=self.chat_kwargs or None)
            return [[o.text for o in out.outputs] for out in outs]
        return self._generate_hf(conversations, cfg, batch_size)

    def _generate_hf(self, conversations, cfg, batch_size):
        import torch
        from tqdm.auto import tqdm
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                                **self.chat_kwargs) for c in conversations]
        # sort by length so batches have little padding
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results: list[list[str]] = [None] * len(prompts)
        torch.manual_seed(cfg.seed)
        for s in tqdm(range(0, len(order), batch_size)):
            idx = order[s:s + batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.llm.device)
            with torch.inference_mode():
                out = self.llm.generate(**enc, max_new_tokens=cfg.max_new_tokens,
                                        do_sample=cfg.temperature > 0,
                                        temperature=cfg.temperature if cfg.temperature > 0 else None,
                                        top_p=cfg.top_p if cfg.temperature > 0 else None,
                                        num_return_sequences=cfg.n,
                                        pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, i in enumerate(idx):
                results[i] = texts[j * cfg.n:(j + 1) * cfg.n]
        return results

    def close(self):
        """Free GPU memory so the next model fits."""
        import torch
        try:
            if self.backend == "vllm":
                from vllm.distributed.parallel_state import (destroy_distributed_environment,
                                                             destroy_model_parallel)
                destroy_model_parallel()
                destroy_distributed_environment()
        except Exception:
            pass
        del self.llm
        gc.collect()
        if torch.cuda.is_initialized():   # don't create a CUDA context in the main process
            torch.cuda.empty_cache()


_T4_PATCH_MARK = "# --- hw4: T4 float32 tile-size patch ---"
_T4_PATCH = _T4_PATCH_MARK + """
_hw4_orig_get_tile_size = _get_tile_size


def _get_tile_size(head_size, sliding_window, element_size, is_prefill):
    # float32 with head_size 256 (Gemma 3): a 32-row KV tile needs 80 KB of shared
    # memory (Q 16 KB + K 32 KB + V 32 KB) but a T4 has 64 KB -> use 16-row tiles (48 KB)
    tile = _hw4_orig_get_tile_size(head_size, sliding_window, element_size, is_prefill)
    return min(tile, 16) if element_size >= 4 and head_size >= 256 else tile
"""


def patch_vllm_attention_for_t4():
    """vLLM's Triton attention picks 32-row KV tiles for Gemma 3, which in float32 needs
    more shared memory than a T4 has (OutOfResources: Required 81920, limit 65536).
    Append a smaller-tile override to the installed module file (so spawned GPU workers
    see it) and patch the already-imported module (so forked workers see it)."""
    import vllm.v1.attention.ops.triton_unified_attention as tua
    with open(tua.__file__, encoding="utf-8") as f:
        src = f.read()
    if _T4_PATCH_MARK not in src:
        with open(tua.__file__, "a", encoding="utf-8") as f:
            f.write("\n\n" + _T4_PATCH)
    if not getattr(tua._get_tile_size, "_hw4", False):
        orig = tua._get_tile_size

        def _get_tile_size(head_size, sliding_window, element_size, is_prefill):
            tile = orig(head_size, sliding_window, element_size, is_prefill)
            return min(tile, 16) if element_size >= 4 and head_size >= 256 else tile

        _get_tile_size._hw4 = True
        tua._get_tile_size = _get_tile_size
    print("patched vLLM Triton attention tile size for T4 float32")


def sanity_check(gen: Generator, n: int = 8) -> bool:
    """Detect float16 overflow: empty or garbled (non-Cyrillic/non-digit) outputs."""
    msgs = [[{"role": "user", "content": f"Обчисли {a} + {a + 7}. Відповідь: <число>"}] for a in range(n)]
    outs = gen.generate(msgs, GenConfig(max_new_tokens=64))
    ok = 0
    for (o,), a in zip(outs, range(n)):
        print(repr(o[:80]))
        ok += str(2 * a + 7) in o
    print(f"sanity: {ok}/{n} correct")
    return ok >= n * 0.75
