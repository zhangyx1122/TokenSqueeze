import argparse
import copy
import random
import sys
import jsonlines
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from transformers import AutoTokenizer

# Update paths if needed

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



def init_worker(path):
    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(path)


def process_pair_longfalse(data, args):
    results = []
    correct_list = []
    incorrect_list = []

    for item in data["completions"]:
        if item["equal"]:
            correct_list.append(item)
        else:
            incorrect_list.append(item)

    correct_list.sort(key=lambda x: x["token_length"])
    incorrect_list.sort(key=lambda x: x["token_length"])
    info = {"cnt": 0}
    if not correct_list:
        return results, info

    acc_rate = len(correct_list) / (len(correct_list) + len(incorrect_list))
    p = (1 - acc_rate) * args.quantile

    correct_list = correct_list[: int(len(correct_list) * p) + 1]

    for chosen_correct in correct_list:
        for candidate in incorrect_list:
            assert chosen_correct["token_length"] <= 8192
            assert candidate["token_length"] <= 8192
            if chosen_correct["token_length"] > candidate["token_length"]:
                
                continue
            new_item = copy.deepcopy(item_r1_template)
            new_item["conversations"][0][
                "value"
            ] = "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> **Final Answer:**\n\\boxed{} </answer>"
            new_item["conversations"][1]["value"] = data["instruction"]
            new_item["chosen"]["value"] = chosen_correct["response"]
            new_item["rejected"]["value"] = candidate["response"]
            results.append(new_item)

    results = random.sample(results, min(len(results), 64))
    info["cnt"] = len(results)
    return results, info


def yield_chunks(reader, chunk_size):
    chunk = []
    for line in reader:
        chunk.append(line)
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def get_dataset(args, writer):
    total = 0
    with ProcessPoolExecutor(
        initializer=init_worker,
        initargs=(args.model_path,),
        max_workers=args.max_workers,
    ) as executor:
        with jsonlines.open(args.data_path) as reader:
            for chunk in yield_chunks(reader, args.chunk_size):
                futures = []
                for data in chunk:
                    futures.append(executor.submit(process_pair_longfalse, data, args))
                for future in tqdm(futures, desc="Processing chunk"):
                    results, info = future.result()
                    total += info["cnt"]
                    for item in results:
                        writer.write(item)
    return total


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--template_type",
        type=str,
        choices=["reinforce", "normal"],
        default="normal",
        help="Type of conversation template to use.",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=100,
        help="Chunk size for processing input file.",
    )
    parser.add_argument(
        "--max_workers", type=int, default=4, help="Number of worker processes."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Input data file path (must be a non-empty string).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output file path for longfalse pairs.",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.2,
        help="Quantile threshold for selecting pairs.",
    )
    return parser.parse_args()


def main():
    args = get_args()
    random.seed(0)
    with jsonlines.open(args.output_path, "w") as writer:
        total_pairs = get_dataset(args, writer)
    print("=== DPO Pair Generation Summary ===")
    print(f"Total pairs generated            : {total_pairs}")
    print("====================================")


if __name__ == "__main__":
    main()