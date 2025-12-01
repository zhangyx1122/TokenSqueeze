import argparse
from copy import deepcopy
import os
import pdb
import random
import sys

import time
import jsonlines
import ray
import torch
from tqdm import tqdm
import transformers

template = "<｜begin▁of▁sentence｜>A conversation between User and Assistant. The user asks a question, and the Assistant solves it.The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> **Final Answer:**\n\\boxed{{}} </answer><｜User｜>{question}.<｜Assistant｜>"


@torch.no_grad()
def get_prob(model, tokenizer, text: str, prefix: str, max_tokens=None):
    # Encode prefix and text into tensors
    prefix_ids = tokenizer.encode(prefix, return_tensors="pt", add_special_tokens=False)
    text_ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)
    if max_tokens is not None:
        text_ids = text_ids[:, :max_tokens]
    input_ids = torch.cat([prefix_ids, text_ids], dim=1).to(model.device)

    # Get model outputs (assuming output[0] is the logits)
    # pdb.set_trace()
    output = model(input_ids)
    logits = output.logits

    # Shift logits for next-token prediction
    shift_logits = logits[:, :-1, :].contiguous()

    # Determine the starting index for text tokens
    start = prefix_ids.size(1) - 1 if prefix_ids.size(1) > 0 else 0

    text_logits = shift_logits[:, start:, :]

    # Compute probabilities for each text token over the vocabulary
    probs = torch.nn.functional.softmax(text_logits, dim=-1)
    return probs.squeeze(0)


@torch.no_grad()
def get_prob_kv(model, tokenizer, kv_cache, content_ids, suffix_ids, max_tokens=None):
    # Encode prefix and text into tensors
    if max_tokens is not None:
        suffix_ids = suffix_ids[:, :max_tokens]
    input_ids = torch.cat([content_ids, suffix_ids], dim=1).to(model.device)

    # Get model outputs (assuming output[0] is the logits)
    # pdb.set_trace()
    output = model(input_ids, past_key_values=deepcopy(kv_cache))
    logits = output.logits

    # Shift logits for next-token prediction
    shift_logits = logits[:, :-1, :].contiguous()

    # Determine the starting index for text tokens
    start = content_ids.size(1) - 1 if content_ids.size(1) > 0 else 0

    suffix_logits = shift_logits[:, start:, :]

    # Compute probabilities for each text token over the vocabulary
    probs = torch.nn.functional.softmax(suffix_logits, dim=-1)
    return probs.squeeze(0)


@torch.no_grad()
def get_kl_divergence(probs1, probs2):
    kl_div = torch.nn.functional.kl_div(probs2.log(), probs1, reduction="none")
    kl_div = kl_div.sum(dim=-1)
    kl_div = kl_div.mean()
    return kl_div


@ray.remote(num_gpus=1)
class kl_actor:
    def __init__(self, model_path, rank, args):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="cuda"
        )

    def check_skip(self, item):
        skip = True
        for idx in range(len(item["sentence_list"])-1):
            for rec in item["output"][idx]["reconstruct"]:
                if rec.get("kl_div", None) is None and rec["token_length"] < item["output"][idx]["original_sentence_length"]:
                    skip = False
                    break
        
        return skip

    def generate(self, item):
        if self.check_skip(item):
            return item
        prompt = template.format(
            question=item["question"],
        )
        step_num = len(item["sentence_list"])
        assert len(item["output"]) == len(item["sentence_list"])
        kv_cache = transformers.DynamicCache()
        with torch.no_grad():
            self.model(
                self.tokenizer.encode(
                    prompt, return_tensors="pt", add_special_tokens=False
                ).to(self.model.device),
                past_key_values=kv_cache,
            )

        for idx in range(step_num - 1):
            suffix = "\n\n".join(item["sentence_list"][idx + 1 :])

            cur_step_ids = self.tokenizer.encode(
                item["sentence_list"][idx] + "\n\n",
                return_tensors="pt",
                add_special_tokens=False,
            )

            suffix_ids = self.tokenizer.encode(
                suffix, return_tensors="pt", add_special_tokens=False
            )

            base_probs = get_prob_kv(
                self.model,
                self.tokenizer,
                kv_cache,
                cur_step_ids,
                suffix_ids,
                max_tokens=512,
            )

            item["output"][idx]["reconstruct"] = list(
                {
                    rec["text"]: rec for rec in item["output"][idx]["reconstruct"]
                }.values()
            )
            
            for rec in item["output"][idx]["reconstruct"]:
                if (
                    rec.get("kl_div", None) is not None
                    or rec["token_length"]
                    >= item["output"][idx]["original_sentence_length"]
                ):
                    continue
                rec_step_ids = self.tokenizer.encode(
                    rec["text"] + "\n\n",
                    return_tensors="pt",
                    add_special_tokens=False,
                )
                rec_probs = get_prob_kv(
                    self.model,
                    self.tokenizer,
                    kv_cache,
                    rec_step_ids,
                    suffix_ids,
                    max_tokens=512,
                )
                kl_div = get_kl_divergence(base_probs, rec_probs)
                rec["kl_div"] = kl_div.item()
                
            with torch.no_grad():
                cur_step_ids = cur_step_ids.to(self.model.device)
                self.model(cur_step_ids, past_key_values=kv_cache)

        return item


if __name__ == "__main__":
    ray.init(log_to_driver=True)
    # args
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, nargs="+", required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--mod_num", type=int, default=1)
    parser.add_argument("--mod_idx", type=int, default=0)

    args = parser.parse_args()
    data_path = args.data_path
    output_path = args.output_path

    num_gpus = torch.cuda.device_count()
    data_list = []
    for f_path in data_path:
        with jsonlines.open(f_path) as reader:
            for item in reader:
                data_list.append(item)
    print("DPO data list: ", len(data_list))
    current_data = []
    if os.path.exists(output_path):
        with jsonlines.open(output_path) as reader:
            for item in reader:
                current_data.append(item)
    print("Input reconstruct data: ", len(current_data))

    alreasy_exist_set = set([item["hash_num"] for item in current_data])
    print("Already exist data: ", len(alreasy_exist_set))
    sys.stdout.flush()
    repeat_set = set()
    waiting_list = []
    total_num, skip_num = 0, 0
    for item in data_list:
        hash16 = item["hash_num"]
        hash10 = int(hash16, 16)
        if hash10 % args.mod_num != args.mod_idx:
            continue
        if hash16 in repeat_set:
            continue
        repeat_set.add(hash16)
        total_num += 1
        if hash16 in alreasy_exist_set:
            skip_num += 1
            continue
        waiting_list.append(item)
    print("Total data: ", total_num)
    print("Skip data: ", skip_num)
    sys.stdout.flush()
    progress = tqdm(total=total_num, desc="Generating")
    progress.update(skip_num)
    sys.stdout.flush()

    num_gpus = min(num_gpus, len(waiting_list))
    random.shuffle(waiting_list)
    sglang_actors = [kl_actor.remote(args.model_path, i, args) for i in range(num_gpus)]
    refs = [None for _ in range(num_gpus)]
    for i in range(num_gpus):
        refs[i] = sglang_actors[i].generate.remote(waiting_list.pop())

    generate_cnt = 0
    start_time = time.time()
    while True:
        ready_refs, _ = ray.wait([_ for _ in refs if _ is not None], timeout=1)
        for ref in ready_refs:
            data = ray.get(ref)
            progress.update(1)
            sys.stdout.flush()
            generate_cnt += 1
            print(
                f" Avg time cost: {(time.time() - start_time) / generate_cnt}, Generate cnt: {generate_cnt}"
            )
            sys.stdout.flush()
            with jsonlines.open(output_path, "a") as writer:
                writer.write(data)
            if len(waiting_list) > 0:
                refs[refs.index(ref)] = sglang_actors[refs.index(ref)].generate.remote(
                    waiting_list.pop()
                )
            else:
                refs[refs.index(ref)] = None
        if all([_ is None for _ in refs]):
            break
