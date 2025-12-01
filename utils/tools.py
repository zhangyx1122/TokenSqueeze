import gc
import hashlib
from matplotlib import pyplot as plt
import transformers
import torch
import torch

# 导入所需的库
import torch
import re


item_r1_template = {
    "conversations": [
        {
            "from": "system",
            "value": "",
        },
        {"from": "human"},
    ],
    "chosen": {"from": "gpt"},
    "rejected": {"from": "gpt"},
}


def get_answer(input_text):
    stack = []
    boxed_start = "\\boxed{"
    last_boxed_content = None
    idx = 0
    reset_cnt = 0

    while idx < len(input_text):
        if input_text[idx : idx + len(boxed_start)] == boxed_start:
            reset_cnt = 0
            stack.append(idx)
            idx += len(boxed_start) - 1
        elif input_text[idx] == "}":
            if stack:
                start_idx = stack.pop()
                if not stack:
                    # 如果栈为空，表示这是一个完整的 \\boxed{} 结构
                    last_boxed_content = input_text[start_idx + len(boxed_start) : idx]
        elif input_text[idx] == "{":
            if stack:
                stack.append(idx)
        elif stack:
            reset_cnt += 1
            if reset_cnt > 128:
                reset_cnt = 0
                stack = []
        idx += 1

    return last_boxed_content


def get_model_and_tokenizer(path: str, device="cpu"):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16
    )
    model.to(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    return model, tokenizer


@torch.no_grad()
def get_ppl(model, tokenizer, text: str, prefix: str, max_tokens=None):
    # Encode prefix and text into tensors
    prefix_ids = tokenizer.encode(prefix, return_tensors="pt", add_special_tokens=False)
    text_ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)
    if max_tokens is not None:
        text_ids = text_ids[:, :max_tokens]
    input_ids = torch.cat([prefix_ids, text_ids], dim=1).to(model.device)

    # Get model outputs (assuming output[0] is the logits)
    logits = model(input_ids).logits

    # Shift logits and labels for next-token prediction
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    # Determine the starting index for loss computation (only for text)
    # For non-empty prefix, the first text token appears at index = prefix length.
    # Because shift_labels[0] corresponds to input_ids[1],
    # we set our start index as (prefix_ids.size(1) - 1).
    start = prefix_ids.size(1) - 1 if prefix_ids.size(1) > 0 else 0

    text_logits = shift_logits[:, start:, :]
    text_labels = shift_labels[:, start:]

    # Compute cross-entropy loss on text tokens
    loss_fct = torch.nn.CrossEntropyLoss(reduction="mean")
    loss = loss_fct(text_logits.view(-1, text_logits.size(-1)), text_labels.view(-1))
    perplexity = torch.exp(loss)
    return perplexity.item()

@torch.no_grad()
def get_prob(model, tokenizer, text: str, prefix: str, max_tokens=None):
    # Encode prefix and text into tensors
    prefix_ids = tokenizer.encode(prefix, return_tensors="pt", add_special_tokens=False)
    text_ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)
    if max_tokens is not None:
        text_ids = text_ids[:, :max_tokens]
    input_ids = torch.cat([prefix_ids, text_ids], dim=1).to(model.device)

    # Get model outputs (assuming output[0] is the logits)
    logits = model(input_ids).logits

    # Shift logits for next-token prediction
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    # Determine the starting index for text tokens
    start = prefix_ids.size(1) - 1 if prefix_ids.size(1) > 0 else 0

    text_logits = shift_logits[:, start:, :]

    # Compute probabilities for each text token over the vocabulary
    probs = torch.nn.functional.softmax(text_logits, dim=-1)
    return probs.squeeze(0)


@torch.no_grad()
def get_ppl_with_sglang(llm, tokenizer, text: list, prefix: list, max_tokens=None):

    # Encode prefix and text into tensors
    # 同样使用 tokenizer 进行编码

    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    text_ids = tokenizer(text, add_special_tokens=False)["input_ids"]

    input_ids = []
    logprob_start_len = []
    assert len(prefix_ids) == len(text_ids)
    batch_size = len(prefix_ids)
    if max_tokens is not None:
        for idx in range(batch_size):
            text_ids[idx] = text_ids[idx][:max_tokens]
            input_ids.append(prefix_ids[idx] + text_ids[idx])
            logprob_start_len.append(len(prefix_ids[idx]) - 1)

    sampling_params = {
        "max_new_tokens": 1,
    }

    outputs = []
    chunk_size = 64
    for idx in range(0, batch_size, chunk_size):
        output = llm.generate(
            input_ids=input_ids[idx : idx + chunk_size],
            sampling_params=sampling_params,
            return_logprob=True,
            logprob_start_len=logprob_start_len[idx : idx + chunk_size],
        )
        outputs.extend(output)
    # for idx in range(batch_size):
    #     output = llm.generate(
    #         input_ids=input_ids[idx],
    #         sampling_params=sampling_params,
    #         return_logprob=True,
    #         logprob_start_len=logprob_start_len[idx],
    #     )
    #     outputs.append(output)

    ppl_list = []
    for idx in range(batch_size):
        logprobs = outputs[idx]["meta_info"]["input_token_logprobs"]
        assert len(logprobs) == len(text_ids[idx])
        logprobs_token_ids = [_[1] for _ in logprobs]
        for log_id, text_id in zip(logprobs_token_ids, text_ids[idx]):
            assert log_id == text_id
        logprobs = [_[0] for _ in logprobs]
        logprobs = torch.tensor(logprobs)
        ppl = torch.exp(-logprobs.mean()).item()
        ppl_list.append(ppl)
    return ppl_list

@torch.no_grad()
def get_prob_with_sglang(llm, tokenizer, text: list, prefix: list, max_tokens=None):
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    text_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    input_ids = []
    logprob_start_len = []
    assert len(prefix_ids) == len(text_ids)
    batch_size = len(prefix_ids)
    if max_tokens is not None:
        for idx in range(batch_size):
            text_ids[idx] = text_ids[idx][:max_tokens]
            input_ids.append(prefix_ids[idx] + text_ids[idx])
            logprob_start_len.append(len(prefix_ids[idx]) - 1)

    sampling_params = {
        "max_new_tokens": 1,
    }

    outputs = []
    chunk_size = 64
    for idx in range(0, batch_size, chunk_size):
        output = llm.generate(
            input_ids=input_ids[idx : idx + chunk_size],
            sampling_params=sampling_params,
            return_logprob=True,
            logprob_start_len=logprob_start_len[idx : idx + chunk_size],
        )
        outputs.extend(output)

    ppl_list = []
    for idx in range(batch_size):
        logprobs = outputs[idx]["meta_info"]["input_token_logprobs"]
        assert len(logprobs) == len(text_ids[idx])
        logprobs_token_ids = [_[1] for _ in logprobs]
        for log_id, text_id in zip(logprobs_token_ids, text_ids[idx]):
            assert log_id == text_id
        logprobs = [_[0] for _ in logprobs]
        logprobs = torch.tensor(logprobs)
        ppl = torch.exp(-logprobs.mean()).item()
        ppl_list.append(ppl)
    return ppl_list


# @torch.no_grad()
# def get_ppl_with_vllm(model, tokenizer, text: str, prefix: str, max_tokens=None):

#     # Encode prefix and text into tensors
#     # 同样使用 tokenizer 进行编码

#     prefix_ids = tokenizer.encode(prefix, return_tensors="pt", add_special_tokens=False)
#     text_ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)

#     if max_tokens is not None:
#         text_ids = text_ids[:, :max_tokens]

#     input_ids = torch.cat([prefix_ids, text_ids], dim=1).tolist()

#     sampling_params = vllm.SamplingParams(
#         max_tokens=1,
#         prompt_logprobs=0,
#     )

#     gc.collect()
#     torch.cuda.empty_cache()
#     outputs = model.generate(
#         prompt_token_ids=input_ids, sampling_params=sampling_params, use_tqdm=False
#     )
#     logprobs = outputs[0].prompt_logprobs
#     logprobs = logprobs[-text_ids.size(1) :]
#     logprobs_token_ids = [list(_.keys())[0] for _ in logprobs]
#     for log_id, text_id in zip(logprobs_token_ids, text_ids[0].tolist()):
#         assert log_id == text_id
#     logprobs = [
#         logprobs[idx][token_id].logprob
#         for idx, token_id in enumerate(text_ids[0].tolist())
#     ]
#     logprobs = torch.tensor(logprobs)
#     ppl = torch.exp(-logprobs.mean()).item()
#     return ppl


@torch.no_grad()
def get_sentence_features(model, tokenizer, prefix: str, sentence_list: list):
    features = []
    sentence_endpos_list = []
    token_ids_list = []
    token_ids_list.extend(tokenizer(prefix, add_special_tokens=False)["input_ids"])
    sentence_endpos_list.append(len(token_ids_list) - 1)
    for sentence in sentence_list:
        token_ids_list.extend(
            tokenizer(sentence, add_special_tokens=False)["input_ids"]
        )
        sentence_endpos_list.append(len(token_ids_list) - 1)
    token_ids = torch.tensor(token_ids_list).to(model.device)
    token_ids = token_ids.unsqueeze(0)
    outputs = model(token_ids, output_hidden_states=True).hidden_states
    outputs = torch.stack(outputs)
    outputs.squeeze_(1)
    outputs = outputs[:, sentence_endpos_list, :]
    outputs = torch.mean(outputs[-3:-2], dim=0)
    return outputs.cpu()


@torch.no_grad()
def get_sentence_entropy(model, tokenizer, prefix: str, sentence_list: list):
    avg_entropy_list = []
    sentence_endpos_list = []
    token_ids_list = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    sentence_endpos_list.append(len(token_ids_list) - 1)

    for sentence in sentence_list:
        token_ids = tokenizer(sentence, add_special_tokens=False)["input_ids"]
        token_ids_list.extend(token_ids)
        sentence_endpos_list.append(len(token_ids_list) - 1)

    token_ids = torch.tensor(token_ids_list).to(model.device).unsqueeze(0)
    logits = model(token_ids).logits

    # Calculate log probabilities
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    for i, end_pos in enumerate(sentence_endpos_list[1:], start=1):
        start_pos = sentence_endpos_list[i - 1] + 1
        sentence_log_probs = log_probs[0, start_pos:end_pos]
        token_indices = token_ids[0, start_pos:end_pos]

        # Gather the log probabilities corresponding to the actual token indices
        gathered_log_probs = sentence_log_probs.gather(
            1, token_indices.unsqueeze(-1)
        ).squeeze(-1)

        # Calculate the entropy of the sentence
        entropy = -gathered_log_probs.sum().item() / (end_pos - start_pos)
        avg_entropy_list.append(entropy)

    return avg_entropy_list


def split_into_sentences(text):
    sentences = text.split("\n\n")

    return sentences


def plot_distribution(
    numbers, bins=20, title="Number Distribution", xlabel="Number", ylabel="Count"
):
    """
    通过绘制直方图展示数字的分布情况。

    :param numbers: 包含数字的列表
    """
    plt.figure(figsize=(10, 6))  # 设置图形的大小为 10x6 英寸
    plt.hist(numbers, bins=bins, edgecolor="black")  # 绘制直方图，bin 的数量为 20

    plt.title(title)  # 设置图表标题
    plt.xlabel(xlabel)  # 设置 x 轴标签
    plt.ylabel(ylabel)  # 设置 y 轴标签

    plt.grid(True)  # 添加网格线
    plt.savefig(
        "/root/workspace/x1rl/long2short/img/number_distribution.png"
    )  # 保存图表为 number_distribution.png


def get_hash_number(input_str, base=16):
    base16 = hashlib.sha256(input_str.encode()).hexdigest()
    if base == 16:
        return base16
    elif base == 10:
        return int(base16, 16)
    else:
        raise ValueError("base must be 10 or 16")


import numpy as np
from collections import Counter


def cosine_similarity(list1, list2):
    # 统计两个列表中每个数字的出现频率
    freq1 = Counter(list1)
    freq2 = Counter(list2)

    # 获取两个列表中所有的唯一元素
    all_elements = list(set(freq1.keys()).union(set(freq2.keys())))

    # 构建向量，缺少的元素默认为0
    vector1 = np.array([freq1.get(e, 0) for e in all_elements])
    vector2 = np.array([freq2.get(e, 0) for e in all_elements])

    # 计算余弦相似度
    dot_product = np.dot(vector1, vector2)  # 点积
    norm1 = np.linalg.norm(vector1)  # 向量1的范数
    norm2 = np.linalg.norm(vector2)  # 向量2的范数

    # 防止除以0的情况
    if norm1 == 0 or norm2 == 0:
        return 0

    return dot_product / (norm1 * norm2)
