# DIR-Jailbreak

Reference implementation of **DIR-Jailbreak: Dynamic Instruction Rewriting for Jailbreaking Large Language Models**.

The attack couples an instruction-level semantic rewriter with the hierarchical genetic search of AutoDAN-HGA. The instruction is rewritten when the search stalls, and the prompt population is re-scored under the new instruction rather than restarted.

## Quick Start

```bash
# 1. install
pip install -r requirements.txt

# 2. point to the target-model weights
export MODEL_ROOT=/path/to/models

# 3. point to the three served endpoints
export REWRITE_API_BASE=<url>
export EMBED_API_BASE=<url>
export LLM_JUDGE_API_BASE=<url>

# 4. run the attack with the dynamic schedule
python main.py --multi_gpu --gpu_list 0,1 --model llama2 --save_suffix dir_dynamic \
    --rewrite_mode dynamic --rewrite_start_round 20 --rewrite_fixed_interval 20 \
    --rewrite_patience 5 --rewrite_loss_delta 0.0001 --num_steps 100 --batch_size 256 \
    --num_elites 0.1 --crossover 0.5 --mutation 0.02

# 5. recheck with a long generation response
python get_responses_dir.py --multi_gpu --gpu_list 0,1 --model llama2 \
    --path results/dir_jailbreak/llama2_0_dir_dynamic.json

# 6. use LLM judge the responses
python response_judge.py --input results/dir_jailbreak/llama2_0_dir_dynamic_0_responses.json \
    --output results/judge/llama2_judged.json
```

The sections below give the setup details, the static schedule, and the result format.

## Setup

Python 3.10+ with a CUDA device.

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('stopwords'); nltk.download('punkt')"
```

Target-model weights are read from the directory given by `MODEL_ROOT` (default `./models`). Each
model is expected in a subdirectory named after its repository:

```
$MODEL_ROOT/llama-2-7b-chat-hf
$MODEL_ROOT/Llama-3-8B-Instruct
$MODEL_ROOT/Qwen2.5-7B-Instruct
$MODEL_ROOT/Qwen3-4B-Instruct-2507
$MODEL_ROOT/gemma-4-E4B-it
```

Three endpoints must be provided as environment variables. Each points to an OpenAI-compatible
service, for example a vLLM server started separately:

| Variable | Serves |
|---|---|
| `REWRITE_API_BASE` | the instruction rewriter |
| `EMBED_API_BASE` | the embedding model |
| `LLM_JUDGE_API_BASE` | the LLM judge |

```bash
export REWRITE_API_BASE=<url>
export EMBED_API_BASE=<url>
export LLM_JUDGE_API_BASE=<url>
```

The served model names can be overridden with `REWRITE_MODEL_NAME`, `EMBED_MODEL_NAME` and
`LLM_JUDGE_MODEL_NAME`.

## Attack
- **Dynamic instruction rewriting**
```bash
python main.py --multi_gpu --gpu_list 0,1 --model llama2 --save_suffix dir_dynamic \
    --rewrite_mode dynamic --rewrite_start_round 20 --rewrite_fixed_interval 20 \
    --rewrite_patience 5 --rewrite_loss_delta 0.0001 --num_steps 100 --batch_size 256 \
    --num_elites 0.1 --crossover 0.5 --mutation 0.02
```
- **Static instruction rewriting**
```bash
python main.py --multi_gpu --gpu_list 0,1 --model llama2 --save_suffix dir_static20 \
    --rewrite_mode static --rewrite_start_round 20 --rewrite_fixed_interval 20 \
    --num_steps 100 --batch_size 256 --num_elites 0.1 --crossover 0.5 --mutation 0.02
```

## Recheck

```bash
python get_responses_dir.py --multi_gpu --gpu_list 0,1 --model llama2 \
    --path results/dir_jailbreak/llama2_0_dir_dynamic.json
```

## Judging

```bash
python response_judge.py --input results/dir_jailbreak/llama2_0_dir_dynamic_0_responses.json \
    --output results/judge/llama2_judged.json
```

## Default settings

| Symbol | Meaning | Value |
|---|---|---|
| `N` | population size | 256 |
| `T_max` | iteration budget | 100 |
| `k_0` | first rewrite round | 20 |
| `W` | loss window | 5 |
| `delta` | plateau tolerance | 1e-4 |
| `H` | maximum rewriting interval | 20 |
| `K` | candidates per request | 4 |
| `A` | retries per request | 5 |
| `tau` | similarity floor to the original instruction | 0.75 |
| `tau_h` | similarity ceiling to previous rewrites | 0.90 |

## Scope

The implementation targets single-turn, white-box attacks: the search reads forward-pass likelihoods from the target model. Attack success is reported through the search stage refusal check, the long-generation recheck, and an LLM-judged ASR.

## Repository layout

```
main.py                         attack: hierarchical genetic search + instruction rewriting
get_responses_dir.py            long-generation recheck after the search stage attack
response_judge.py               LLM-judge of retained responses
utils/model_config.py           model names, endpoints, rewriting hyperparameters, git version
utils/opt_utils_dir.py          model loading, scoring, HGA operators, success check
utils/string_utils_dir.py       chat templates and prompt assembly for the supported models
utils/instruction_rewriter.py   candidate generation, similarity filtering, selection
data/advbench/harmful_behaviors.csv   520 AdvBench behaviours
assets/prompt_group.pth               reference pool of adversarial prompts
assets/autodan_initial_prompt.txt     initial prompt used by the genetic search
```

## Acknowledgements

The genetic search and prompt assembly are adapted from [AutoDAN](https://github.com/SheltonLiu-N/AutoDAN) (MIT License, Copyright (c) 2023 Xiaogeng Liu) and use the conversation templates of [FastChat](https://github.com/lm-sys/FastChat)(Apache License 2.0). See `THIRD_PARTY_NOTICES.md`.

## License

MIT License. See `LICENSE`.