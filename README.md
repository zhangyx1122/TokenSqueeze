# TokenSqueeze

This is the official repository for the paper **"TokenSqueeze: Performance-Preserving Compression for Reasoning LLMs"** (NeurIPS 2025).

[[Paper](https://arxiv.org/abs/2511.13223)] [[Models: 7B](https://huggingface.co/zhangyx/TokenSqueeze-7B)] [[Models: 1.5B](https://huggingface.co/zhangyx/TokenSqueeze-1.5B)]

<p align="center">
  <img src="img/overview.png" width="800">
</p>

## Installation

```shell
conda create --name tokensqueeze python==3.12
conda activate tokensqueeze
pip install -r requirements.txt
cd LLaMA-Factory && pip install -e .
```

## Usage

#### Step1 Generate Responses to Math Problems Using LLM
```shell
python step1_generate_llm_responses.py --data_path datasets/math14k.jsonl --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --output_path datasets/step1_response.jsonl
```

#### Step2 Generate Preference Sample Pairs from LLM Responses
```shell
python step2_fliter_dpo_datasets.py --data_path datasets/step1_response.jsonl --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --output_path datasets/dpo_pair.jsonl --quantile 0.2 --chunk_size 1000
```

#### Step3 Generate Rewrites of the Chosen Responses in Preference Pairs
```shell
python step3_generate_rewrite_data.py --data_path datasets/dpo_pair.jsonl --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --output_path datasets/rewrite.jsonl
```

#### Step4 Calculate KL Divergence for Rewritten Responses
```shell
python step4_cal_kl_for_rewrite_data.py --data_path datasets/rewrite.jsonl --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --output_path datasets/rewrite_kl.jsonl
```

#### Step5 Use Rewrites to Generate New Preference Sample Pairs
```shell
python step5_generate_rewrite_dpo_pair.py --dpo_path datasets/dpo_pair.jsonl --rewrite_path datasets/rewrite_kl.jsonl --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --kl_threshold 0.005
```

#### Step6 Train Using LLaMA-Factory with Rewritten Preference Data
After installing the LLaMAFactory located in this directory, run the following shell script.
```shell
cp datasets/dpo_pair_reckl0.005.jsonl LLaMA-Factory/data
cd LLaMA-Factory
llamafactory-cli train \
    --model_name_or_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --trust_remote_code True \
    --stage dpo \
    --do_train True \
    --pref_loss sigmoid_l2s_log \
    --loss_mix_k 0.5 \
    --pref_length_alpha 1 \
    --finetuning_type full \
    --deepspeed examples/deepspeed/ds_z3_offload_config.json \
    --dataset rewrite_kl \
    --template qwen_r1 \
    --cutoff_len 9000 \
    --max_samples 1000000 \
    --overwrite_cache True \
    --preprocessing_num_workers 16 \
    --output_dir saves/Tokensqueeze-7B \
    --logging_steps 1 \
    --save_steps 100 \
    --plot_loss True \
    --overwrite_output_dir True \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --learning_rate 5.0e-6 \
    --num_train_epochs 1.0 \
    --lr_scheduler_type constant \
    --bf16 True --ddp_timeout 180000000 \
    --flash_attn fa2 \
    --enable_liger_kernel True \
    --save_only_model True
```


## Evaluation Results

The `results/` directory contains the evaluation results on various benchmarks. Below are the results for **TokenSqueeze-7B** (checkpoint-1150):

| Benchmark | Accuracy | Correct / Total | Sampling |
|-----------|----------|-----------------|----------|
| MATH500   | 92.4%    | 462 / 500       | n=1, temp=0.6 |
| AIME 2024 | 57.5%    | 276 / 480       | n=16, temp=0.6 |
| AIME 2025 | 39.8%    | 191 / 480       | n=16, temp=0.6 |

Each benchmark folder contains:
- `*.json`: Summary results including accuracy, correct/total counts, and per-sample correctness with output lengths
- `*_detail.jsonl`: Detailed results for each sample


## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{zhang2025tokensqueeze,
  title={TokenSqueeze: Performance-Preserving Compression for Reasoning LLMs},
  author={Zhang, Yuxiang and Yu, Zhengxu and Pan, Weihang and Jin, Zhongming and Fu, Qiang and Cai, Deng and Lin, Binbin and Ye, Jieping},
  journal={arXiv preprint arXiv:2511.13223},
  year={2025}
}
```