import random
import sys

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import ray
import sglang as sgl
import jsonlines
import torch
import transformers

from tqdm import tqdm

template = "<｜begin▁of▁sentence｜>A conversation between User and Assistant. The user asks a question, and the Assistant solves it.The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> **Final Answer:**\n\\boxed{{}} </answer><｜User｜>{question}.<｜Assistant｜>"

@ray.remote(num_gpus=1)
class sglang_actor:
    def __init__(self, model_path, rank, args):
        self.llm = sgl.Engine(
            model_path=model_path,
            dtype="bfloat16",
            port=21333 + rank * 1000,
            log_level="ERROR",
            mem_fraction_static = 0.7,
            disable_radix_cache=args.disable_radix_cache,
        )
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)

    def generate(self, item):
        question = item["conversations"][1]["value"]
        text = item["chosen"]["value"]

        sentence_list = text.split("\n\n")
        sentence_list = [_.strip() for _ in sentence_list]
        sentence_list = [_ for _ in sentence_list if len(_) > 0]
        sample_prefix = template.format(question=question)
        data = {}
        hash_num = get_item_hash_number(item, 16)
        data["hash_num"] = hash_num
        data["question"] = question
        data["response"] = text
        data["sentence_list"] = sentence_list
        data["output"] = []
        n = 64
        for idx, sentence in enumerate(sentence_list[:-1]):

            prefix = sample_prefix + "\n\n" + "\n\n".join(sentence_list[:idx]) + "\n\n"
            suffix = "\n\n".join(sentence_list[idx + 1 :])
            sentence_length = len(
                self.tokenizer(sentence, add_special_tokens=False)["input_ids"]
            )

            sampling_params = {
                "n": n,
                "temperature": 1.0,
                "top_p": 0.95,
                "max_new_tokens": (
                    sentence_length
                ),
                "stop": ["\n\n"],
            }
            outputs = self.llm.generate(prefix, sampling_params)
            rec_list = []
            for output in outputs:
                if (
                    output["meta_info"]["finish_reason"]["type"] != "stop"
                    or output["meta_info"]["finish_reason"]["matched"] != "\n\n"
                ):
                    continue
                assert "\n\n" not in output["text"]

                text = output["text"].strip()
                token_length = len(
                    self.tokenizer(text, add_special_tokens=False)["input_ids"]
                )
                rec_list.append({"text": text, "token_length": token_length})

            reconstruct_item = {
                "reconstruct": rec_list,
                "original_sentence": sentence,
                "original_sentence_length": sentence_length,
            }

            data["output"].append(reconstruct_item)
        item = {
            "reconstruct": [],
            "original_sentence": sentence_list[-1],
            "original_sentence_length": len(
                self.tokenizer(sentence_list[-1], add_special_tokens=False)["input_ids"]
            ),
        }
        data["n"] = n
        data["output"].append(item)
        return data



def get_item_hash_number(item, base=16):
    base16 = hashlib.sha256((item["chosen"]["value"]).encode()).hexdigest()
    if base == 16:
        return base16
    elif base == 10:
        return int(base16, 16)
    else:
        raise ValueError("base must be 10 or 16")


if __name__ == "__main__":
    ray.init(log_to_driver=True)
    # args
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, nargs="+", required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--disable_radix_cache", action="store_true")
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
        hash10 = get_item_hash_number(item, 10)
        hash16 = get_item_hash_number(item, 16)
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
    sglang_actors = [sglang_actor.remote(args.model_path, i, args) for i in range(num_gpus)]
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
