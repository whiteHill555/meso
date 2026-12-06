# llm_client.py - 支持本地模型

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

from compute_stats import (
    get_call_context,
    get_active_stats,
    record_llm_call,
    set_call_context,
)

_global_model = None
_global_tokenizer = None
_global_model_path = None

def init_local_model(model_path="./models/qwen2.5-7b-instruct"):
    """初始化本地模型"""
    global _global_model, _global_tokenizer, _global_model_path
    
    if _global_model is None or _global_model_path != model_path:
        load_start = time.perf_counter()
        print(f"Loading model from {model_path}...")
        _global_model_path = model_path
        _global_tokenizer = AutoTokenizer.from_pretrained(model_path)
        _global_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        if _global_tokenizer.pad_token is None:
            _global_tokenizer.pad_token = _global_tokenizer.eos_token
        print("Model loaded successfully!")
        stats = get_active_stats()
        if stats is not None:
            stats.record_model_loading(time.perf_counter() - load_start)
    
    return _global_model, _global_tokenizer

def local_query(prompt, temperature=0.5, max_new_tokens=128, model_path="./models/qwen2.5-7b-instruct", **kwargs):
    """本地模型推理 - 自动初始化"""
    # 🔥 关键修改：如果模型未初始化，自动初始化
    if _global_model is None:
        init_local_model(model_path)
    
    model, tokenizer = _global_model, _global_tokenizer
    
    call_start = time.perf_counter()
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(formatted, return_tensors="pt")
    inputs = {k: v.to("cuda") for k, v in inputs.items()}
    
    if temperature == 0:
        temperature = 0.01
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    input_tokens = int(inputs["input_ids"].shape[1])
    output_tokens = int(max(0, outputs.shape[1] - input_tokens))
    record_llm_call(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        elapsed=time.perf_counter() - call_start,
    )
    return response

# ========== 兼容接口 ==========
def llm_query(client, data, type="local", task=False, temperature=0.5, **kwargs):
    set_call_context(call_type="prompt_generation")
    model_path = kwargs.get("local_model_path", "./models/qwen2.5-7b-instruct")
    return local_query(data, temperature=temperature, model_path=model_path)

def paraphrase(client, sentence, type="local", temperature=0.5, **kwargs):
    set_call_context(call_type="prompt_generation")
    model_path = kwargs.get("local_model_path", "./models/qwen2.5-7b-instruct")
    # 兼容批量列表输入
    if isinstance(sentence, list):
        output_list = []
        for s in sentence:
            p = f"Please paraphrase the following instruction in a different way while keeping the same meaning:\n\n{s}"
            res = local_query(p, temperature=temperature, model_path=model_path)
            output_list.append(res.strip())
        return output_list
    # 单条逻辑
    prompt = f"Please paraphrase the following instruction in a different way while keeping the same meaning:\n\n{sentence}"
    return local_query(prompt, temperature=temperature, model_path=model_path)

def llm_cls(dataset, client, type="local", temperature=0.5, **kwargs):
    results = []
    for data in dataset:
        pred = local_query(data, temperature=temperature)
        results.append(pred)
    return results

def llm_init(auth_path, llm_type, setting):
    return {}

def turbo_query(prompt, temperature=0.5, **kwargs):
    return local_query(prompt, temperature=temperature)

def davinci_query(prompts, client=None, temperature=0.5, **kwargs):
    if isinstance(prompts, list):
        return [local_query(p, temperature=temperature) for p in prompts]
    return local_query(prompts, temperature=temperature)
