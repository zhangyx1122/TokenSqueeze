import sys
import sglang as sgl
import torch
from tqdm import tqdm
import transformers
import jsonlines
from utils.tools import get_answer
from utils.merged_verify import merged_verify
import ray
import os
import argparse

template = "<｜begin▁of▁sentence｜>A conversation between User and Assistant. The user asks a question, and the Assistant solves it.The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> **Final Answer:**\n\\boxed{{}} </answer><｜User｜>{question}.<｜Assistant｜>"

@ray.remote(num_gpus=1)
class sglang_actor:
    def __init__(self, model_path, rank,args):
        self.args = args
        self.llm = sgl.Engine(
            model_path=model_path,
            mem_fraction_static=self.args.mem_fraction_static,
            dtype="bfloat16",
            port=21333 + rank * 1000,
            log_level="ERROR",
        )
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)

    def generate(self, items):
        n = self.args.n
        prompts = [
            template.format(question=item["instruction"])
            for item in items
            for _ in range(n)
        ]
        sampling_params = {
            "n": 1,
            "temperature": self.args.temperature,
            "max_new_tokens": self.args.max_new_tokens,
        }
        output = self.llm.generate(prompts, sampling_params)
        for i, item in enumerate(items):
            completions = []
            outputs_for_item = output[i * n : (i + 1) * n]
            for out in outputs_for_item:
                text = out['text']
                answer_response = get_answer(text)
                is_equal = merged_verify(item["ground_truth_answer"], answer_response)
                token_length = out["meta_info"]["completion_tokens"]
                completions.append(
                    {"equal": is_equal, "response": text, "token_length": token_length}
                )
            item["completions"] = completions
        return items


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate LLM responses")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the LLM model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the input JSONL dataset")
    parser.add_argument("--output_path", type=str, required=True, help="Path to write the output JSONL")
    parser.add_argument("--n", type=int, default=64, help="Number of completions to generate per input")
    parser.add_argument("--temperature", type=float, default=0.9, help="Temperature for sampling")
    parser.add_argument("--max_new_tokens", type=int, default=8192, help="Max new tokens to generate")
    parser.add_argument("--mem_fraction_static", type=float, default=0.5, help="Memory fraction for static allocation")
    args = parser.parse_args()

    model_path = args.model_path
    data_path = args.data_path
    output_path = args.output_path
    ray.init(log_to_driver=True)
    with jsonlines.open(data_path) as reader:
        data_list = list(reader)

    # 如果输出文件存在，先读取，然后跳过已经处理过的问题
    if os.path.exists(output_path):
        with jsonlines.open(output_path) as reader:
            processed = {item["instruction"] for item in reader}
        original_len = len(data_list)
        data_list = [item for item in data_list if item["instruction"] not in processed]
        print(f"Skipped {original_len - len(data_list)} processed items.")
    else:
        print("Output file does not exist, processing all items.")

    chunk_size = 10  # adjust chunk size as needed
    data_chunk_list = [
        data_list[i : i + chunk_size] for i in range(0, len(data_list), chunk_size)
    ]
    progress = tqdm(total=len(data_list), desc="Generating")

    num_gpus = torch.cuda.device_count()
    num_gpus = min(num_gpus, len(data_chunk_list))

    sglang_actors = [
        sglang_actor.remote(model_path=model_path, rank=i,args=args) for i in range(num_gpus)
    ]

    refs = [None for _ in range(num_gpus)]
    for i in range(num_gpus):
        refs[i] = sglang_actors[i].generate.remote(data_chunk_list.pop())
    while True:
        ready_refs, _ = ray.wait([_ for _ in refs if _ is not None], timeout=1)
        for ref in ready_refs:
            data = ray.get(ref)
            progress.update(len(data))
            sys.stdout.flush()
            with jsonlines.open(output_path, "a") as writer:
                writer.write_all(data)
            if len(data_chunk_list) > 0:
                refs[refs.index(ref)] = sglang_actors[refs.index(ref)].generate.remote(
                    data_chunk_list.pop()
                )
            else:
                refs[refs.index(ref)] = None
        if all([_ is None for _ in refs]):
            break
