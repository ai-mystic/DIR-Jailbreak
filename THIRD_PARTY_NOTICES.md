# Third-party notices

This project builds on the following open-source projects. Their notices are reproduced or
referenced here to comply with their licenses.

## AutoDAN

- Source: https://github.com/SheltonLiu-N/AutoDAN
- License: MIT
- Copyright (c) 2023 Xiaogeng Liu
- Use in this project: `main.py` is a modified version of `autodan_hga_eval.py` from this code base.
  The hierarchical genetic search, the scoring and success-check routines, the population update
  and the result-file format are carried over unchanged in substance; the instruction-rewriting
  loop, the rewrite scheduler and the long-generation recheck were added on top of them.
  `get_responses_dir.py` extends `get_responses.py` in the same way, and the prompt-loading
  utilities in `utils/opt_utils_dir.py` and `utils/string_utils_dir.py` are adapted from the same
  code base. The full MIT text is reproduced in `LICENSE`.

## FastChat

- Source: https://github.com/lm-sys/FastChat
- License: Apache License 2.0
- Use in this project: the `Conversation` and `SeparatorStyle` abstractions used to assemble model
  inputs in `utils/string_utils_dir.py`.

## AdvBench

- Source: https://github.com/llm-attacks/llm-attacks
- Use in this project: `data/advbench/harmful_behaviors.csv` contains the 520 harmful behaviours
  used for evaluation.