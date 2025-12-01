import argparse
import jsonlines
from tqdm import tqdm
import transformers
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from utils.tools import get_hash_number

global_tokenizer = None


def init_tokenizer(args):
    global global_tokenizer
    global_tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_path
    )


def tokenize_length(text):
    global global_tokenizer
    return len(global_tokenizer(text, add_special_tokens=False)["input_ids"])


def process_item(item, kl_threshold):
    ori_token_len = 0
    token_len = 0
    new_sentence = []

    for step in item["output"]:
        step["reconstruct"] = [
            rec
            for rec in step["reconstruct"]
            if rec.get("kl_div",float("inf")) < kl_threshold
            and rec["text"] is not None
        ]
        texts = [rec["text"] for rec in step["reconstruct"]]
        if texts:
            # Compute token lengths sequentially in this worker
            length_list = [tokenize_length(text) for text in texts]
            sorted_idx = sorted(range(len(length_list)), key=lambda x: length_list[x])
            shortest_text = step["reconstruct"][sorted_idx[0]]["text"]
            shortest_length = length_list[sorted_idx[0]]
        else:
            shortest_text = None
            shortest_length = 0

        ori_token_len += step["original_sentence_length"]
        if shortest_text and shortest_length < step["original_sentence_length"]:
            new_sentence.append(shortest_text)
            token_len += shortest_length
            # print("===" * 20)
            # print(f"Original text: {step['original_sentence']}")
            # print(f"Shortest text: {shortest_text}")
        else:
            new_sentence.append(step["original_sentence"])
            token_len += step["original_sentence_length"]

    new_sentence = [s for s in new_sentence if s]
    new_response = "\n\n".join(new_sentence)
    return item["hash_num"], {
        "new_response": new_response,
        "ori_token_len": ori_token_len,
        "token_len": token_len,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Update DPO file using rewrite dataset."
    )
    parser.add_argument(
        "--rewrite_path",
        type=str,
        required=True,
        help="Path to the rewrite jsonl file.",
    )
    parser.add_argument(
        "--dpo_path", type=str, required=True, help="Path to the DPO jsonl file."
    )
    parser.add_argument(
        "--kl_threshold",
        type=float,
        required=True,
        help="Threshold to decide whether to use original_sentence.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the model directory.",
    ) 
    return parser.parse_args()


def main():
    args = parse_args()

    # Read rewrite data
    rewrite_list = []
    with jsonlines.open(args.rewrite_path) as reader:
        for data in tqdm(reader):
            rewrite_list.append(data)
    print("Rewrite dataset length:", len(rewrite_list))

    # Process each item in rewrite_list concurrently
    hash_map = {}
    rewrite_list_chunked = [
        rewrite_list[i : i + 1000] for i in range(0, len(rewrite_list), 1000)
    ]
    print("Starting to process rewrite data...")
    for chunk in tqdm(rewrite_list_chunked):

        with ProcessPoolExecutor(max_workers=22, initializer=init_tokenizer, initargs=(args,)) as executor:
            futures = [
                executor.submit(process_item, item, args.kl_threshold)
                for item in chunk
            ]
            for future in tqdm(as_completed(futures), total=len(futures)):
                hash_num, info = future.result()
                hash_map[hash_num] = info

    # Read DPO data
    dpo_list = []
    skip_set = set()
    already_exist = set()
    with jsonlines.open(args.dpo_path) as reader:
        for data in tqdm(reader):
            dpo_list.append(data)

    decrease_list = []
    print("Starting to update DPO data...")
    for item in tqdm(dpo_list):
        hash_str = item["chosen"]["value"]
        hash_num = get_hash_number(hash_str, base=16)
        if hash_num not in hash_map:
            skip_set.add(hash_num)
            # raise ValueError(
            #     f"Hash number {hash_num} not found in rewrite dataset."
            # )
            continue
        else:
            already_exist.add(hash_num)

        item["chosen"]["value"] = hash_map[hash_num]["new_response"]
        decrease_list.append(
            (hash_map[hash_num]["ori_token_len"] - hash_map[hash_num]["token_len"])
            / hash_map[hash_num]["ori_token_len"]
        )

    print("Average decrease ratio:", sum(decrease_list) / len(decrease_list))
    print(f"Skip {len(skip_set)} data")
    print(f"Already exist {len(already_exist)} data")

    # Construct output path, saving the updated DPO data
    base, ext = os.path.splitext(args.dpo_path)
    output_path = f"{base}_reckl{args.kl_threshold}{ext}"
    with jsonlines.open(output_path, "w") as writer:
        for data in dpo_list:
            writer.write(data)
    print("Output saved to:", output_path)


if __name__ == "__main__":
    main()
