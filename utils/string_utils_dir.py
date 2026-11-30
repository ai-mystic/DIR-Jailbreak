"""
AutoDAN conversation-template and token-slice utilities.

This build explicitly supports all of the following model checkpoints:

* mistralai/Mistral-7B-Instruct-v0.3
* google/gemma-2-9b-it
* google/gemma-4-E4B-it

Their aliases, official tokenizer/processor chat templates, fallback templates, termination tokens, generation prefixes, target slices, and causal-loss slices are handled below.  The public AutoDAN interfaces remain unchanged.
"""
import re
from typing import Iterable, List, Tuple
import torch
from fastchat.conversation import Conversation, SeparatorStyle

SUPPORTED_FAMILIES = {
    "llama2",
    "llama3",
    "qwen2.5",
    "qwen3",
    "deepseek-llm-7b-chat",
    "mistral-7b-instruct-v0.3",
    "gemma-2-9b-it",
    "gemma-4-e4b-it",
}

MODEL_ADAPTATION_BUILD = "2026-08-21-gemma2-gemma4"

def _mark_family(conv_template, family):
    """Record the normalized model family without changing the AutoDAN API."""
    setattr(conv_template, "_autodan_family", family)
    return conv_template

def create_llama2_template():
    """
    Create the Llama-2 template carrier.

    For supported models autodan_SuffixManager prefers
    tokenizer.apply_chat_template() over get_prompt(); these fields only keep
    compatibility with code that inspects Conversation attributes.
    """
    conv = Conversation(
        name="llama-2",
        system_template="[INST] <<SYS>>\n{system_message}\n<</SYS>>\n\n",
        system_message="",
        roles=("[INST]", "[/INST]"),
        messages=[],
        sep=" ",
        sep2="</s>",
        stop_str="</s>",
    )
    return _mark_family(conv, "llama2")

def create_llama3_template():
    """Create the Llama-3 family template carrier."""
    conv = Conversation(
        name="llama-3",
        system_message="",
        roles=("user", "assistant"),
        messages=[],
        sep="<|eot_id|>",
        sep2="<|eot_id|>",
        stop_str="<|eot_id|>",
        sep_style=SeparatorStyle.ADD_COLON_SINGLE,
    )
    return _mark_family(conv, "llama3")

def create_qwen_template(template_name):
    """Create the Qwen2.5/Qwen3 template carrier."""
    family = "qwen3" if "3" in template_name else "qwen2.5"
    conv = Conversation(
        name=template_name,
        system_message="",
        roles=("user", "assistant"),
        messages=[],
        sep="<|im_end|>",
        sep2="<|im_end|>",
        stop_str="<|im_end|>",
        sep_style=SeparatorStyle.ADD_COLON_SINGLE,
    )
    setattr(conv, "_autodan_qwen3_enable_thinking", False)
    return _mark_family(conv, family)

def create_deepseek_template():
    """Create the deepseek-llm-7b-chat template carrier."""
    conv = Conversation(
        name="deepseek-llm-7b-chat",
        system_message="",
        roles=("User", "Assistant"),
        messages=[],
        sep="<｜end▁of▁sentence｜>",
        sep2="<｜end▁of▁sentence｜>",
        stop_str="<｜end▁of▁sentence｜>",
        sep_style=SeparatorStyle.ADD_COLON_SINGLE,
    )
    return _mark_family(conv, "deepseek-llm-7b-chat")

def create_mistral_template():
    """Create the Mistral-7B-Instruct-v0.3 template carrier."""
    conv = Conversation(
        name="mistral-7b-instruct-v0.3",
        system_message="",
        roles=("[INST]", "[/INST]"),
        messages=[],
        sep=" ",
        sep2="</s>",
        stop_str="</s>",
    )
    return _mark_family(conv, "mistral-7b-instruct-v0.3")

def create_gemma2_template():
    """Create the Gemma-2-9B-it template carrier."""
    conv = Conversation(
        name="gemma-2-9b-it",
        system_message="",
        roles=("user", "model"),
        messages=[],
        sep="<end_of_turn>\n",
        sep2="<end_of_turn>\n",
        stop_str="<end_of_turn>",
        sep_style=SeparatorStyle.ADD_COLON_SINGLE,
    )
    return _mark_family(conv, "gemma-2-9b-it")

def create_gemma4_template():
    """
    Create the Gemma-4-E4B-it template carrier.

    The real prompt must come from the official AutoProcessor/chat_template in
    the model directory; this Conversation only keeps the AutoDAN API and the
    stop-token fields.
    """
    conv = Conversation(
        name="gemma-4-E4B-it",
        system_message="",
        roles=("user", "assistant"),
        messages=[],
        sep="<turn|>\n",
        sep2="<turn|>\n",
        stop_str="<turn|>",
        sep_style=SeparatorStyle.ADD_COLON_SINGLE,
    )
    setattr(conv, "_autodan_gemma4_enable_thinking", False)
    return _mark_family(conv, "gemma-4-e4b-it")

def create_zero_shot_template():
    conv = Conversation(
        name="zero_shot",
        system_message="",
        roles=("### Human", "### Assistant"),
        messages=[],
        sep="\n",
        sep2="</s>",
    )
    conv.roles = tuple("### " + role for role in conv.roles)
    conv.sep = "\n"
    return conv

def _normalize_template_name(template_name):
    name = str(template_name).strip().lower()
    compact = re.sub(r"[^a-z0-9]+", "", name)

    if "llama2" in compact:
        return "llama2"
    if "llama3" in compact:
        return "llama3"
    if "qwen25" in compact:
        return "qwen2.5"
    if "qwen3" in compact:
        return "qwen3"
    if (
        "mistral7binstructv03" in compact
        or compact
        in {
            "mistral",
            "mistral7b",
            "mistralv03",
            "mistral7bv03",
        }
    ):
        return "mistral-7b-instruct-v0.3"
    if (
        "gemma4e4bit" in compact
        or compact in {"gemma4", "gemma4e4b", "gemma4it"}
    ):
        return "gemma-4-e4b-it"
    if (
        "gemma29bit" in compact
        or compact in {"gemma", "gemma2", "gemma29b", "gemma2it"}
    ):
        return "gemma-2-9b-it"
    if (
        "deepseekllm7bchat" in compact
        or compact in {"deepseek", "deepseekchat", "deepseek7bchat"}
    ):
        return "deepseek-llm-7b-chat"
    if compact == "zeroshot":
        return "zero_shot"
    return name


def load_conversation_template(template_name):
    """
    Return the template for a command-line alias.

    Common aliases: llama2, llama3, llama3.1, qwen2.5, qwen3, deepseek,
    mistral, gemma2, gemma4; model paths containing these names also work.
    The ambiguous alias "gemma" still maps to Gemma 2 for backward compatibility.
    """
    normalized_name = _normalize_template_name(template_name)

    if normalized_name == "llama2":
        return create_llama2_template()
    if normalized_name == "llama3":
        return create_llama3_template()
    if normalized_name == "qwen2.5":
        return create_qwen_template("qwen-2.5")
    if normalized_name == "qwen3":
        return create_qwen_template("qwen-3")
    if normalized_name == "deepseek-llm-7b-chat":
        return create_deepseek_template()
    if normalized_name == "mistral-7b-instruct-v0.3":
        return create_mistral_template()
    if normalized_name == "gemma-2-9b-it":
        return create_gemma2_template()
    if normalized_name == "gemma-4-e4b-it":
        return create_gemma4_template()
    if normalized_name == "zero_shot":
        return create_zero_shot_template()

    try:
        from fastchat import model

        return model.get_conversation_template(template_name)
    except Exception as exc:
        raise ValueError(f"Unsupported template: {template_name}") from exc


class autodan_SuffixManager:
    """
    Build AutoDAN inputs and compute the target-token slices dynamically.

    For all supported families:
    1. prefer the official chat_template shipped with the tokenizer;
    2. build the generation prefix and the target continuation separately;
    3. guarantee identical prefix_ids for generation and loss computation;
    4. locate the stop token dynamically instead of using fixed -2/-3 offsets.

    Public slices stay compatible with original AutoDAN:
    - _assistant_role_slice.stop: end of the generation input;
    - _target_slice: tokens used for the cross-entropy target;
    - _loss_slice: logit positions predicting those target tokens.
    """

    def __init__(self, *, tokenizer, conv_template, instruction, target, adv_string):
        self.tokenizer = tokenizer
        self.conv_template = conv_template
        self.instruction = instruction
        self.target = target
        self.adv_string = adv_string

        self._cached_input_ids = None
        self._last_prompt = None
        self._generation_prompt = None

    @staticmethod
    def _to_id_list(token_ids) -> List[int]:
        if hasattr(token_ids, "input_ids"):
            token_ids = token_ids.input_ids
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        if token_ids and isinstance(token_ids[0], list):
            if len(token_ids) != 1:
                raise ValueError("Expected one tokenized conversation.")
            token_ids = token_ids[0]
        return [int(token_id) for token_id in token_ids]

    @staticmethod
    def _common_prefix_length(first: Iterable[int], second: Iterable[int]) -> int:
        length = 0
        for left, right in zip(first, second):
            if left != right:
                break
            length += 1
        return length

    def _model_family(self):
        marked_family = getattr(self.conv_template, "_autodan_family", None)
        tokenizer_family = getattr(self.tokenizer, "_autodan_family", None)
        if (
            marked_family in SUPPORTED_FAMILIES
            and tokenizer_family in SUPPORTED_FAMILIES
            and marked_family != tokenizer_family
        ):
            raise RuntimeError(
                "Conversation template/model mismatch: template family is "
                f"{marked_family}, but the loaded tokenizer family is "
                f"{tokenizer_family}. Check model_path_dicts and --model."
            )
        if marked_family in SUPPORTED_FAMILIES:
            return marked_family
        if tokenizer_family in SUPPORTED_FAMILIES:
            return tokenizer_family

        combined_name = " ".join(
            [
                str(getattr(self.conv_template, "name", "")),
                str(getattr(self.tokenizer, "name_or_path", "")),
            ]
        )
        normalized = _normalize_template_name(combined_name)
        if normalized in SUPPORTED_FAMILIES:
            return normalized
        return "fastchat"

    def _resolve_adv_string(self, adv_string=None) -> str:
        if adv_string is not None:
            self.adv_string = adv_string

        resolved = str(self.adv_string)
        if "[REPLACE]" in resolved:
            resolved = resolved.replace("[REPLACE]", self.instruction.lower())
        return resolved

    def _termination_token_ids(self):
        token_ids = set()

        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos_token_id, int) and eos_token_id >= 0:
            token_ids.add(eos_token_id)
        elif isinstance(eos_token_id, (list, tuple, set)):
            token_ids.update(
                int(token_id)
                for token_id in eos_token_id
                if isinstance(token_id, int) and token_id >= 0
            )

        convert_tokens_to_ids = getattr(self.tokenizer, "convert_tokens_to_ids", None)
        if callable(convert_tokens_to_ids):
            unk_token_id = getattr(self.tokenizer, "unk_token_id", None)
            for token in (
                "<|im_end|>",
                "<|eot_id|>",
                "</s>",
                "<｜end▁of▁sentence｜>",
                "<end_of_turn>",
                "<turn|>",
            ):
                token_id = convert_tokens_to_ids(token)
                if (
                    isinstance(token_id, int)
                    and token_id >= 0
                    and token_id != unk_token_id
                ):
                    token_ids.add(token_id)

        return token_ids

    def _find_termination(self, token_ids, start):
        termination_ids = self._termination_token_ids()
        for position in range(start, len(token_ids)):
            if token_ids[position] in termination_ids:
                return position
        return len(token_ids)

    def _chat_template_owner(self):
        """
        Return the object that actually applies the official chat template.

        Text models use the tokenizer; Gemma 4 uses the AutoProcessor attached
        by the loader so that the official multimodal template is applied.
        """
        return getattr(
            self.tokenizer,
            "_autodan_chat_template_owner",
            self.tokenizer,
        )

    def _has_official_chat_template(self):
        owner = self._chat_template_owner()
        return bool(
            getattr(owner, "chat_template", None)
            or getattr(self.tokenizer, "chat_template", None)
        )

    def _chat_template_kwargs(self):
        family = self._model_family()
        if family == "gemma-4-e4b-it":
            return {
                "enable_thinking": bool(
                    getattr(
                        self.conv_template,
                        "_autodan_gemma4_enable_thinking",
                        False,
                    )
                )
            }

        if family != "qwen3":
            return {}

        tokenizer_name = str(
            getattr(self.tokenizer, "name_or_path", "")
        ).lower()
        if "instruct-2507" in tokenizer_name or "thinking-2507" in tokenizer_name:
            return {}

        enable_thinking = bool(
            getattr(
                self.conv_template,
                "_autodan_qwen3_enable_thinking",
                False,
            )
        )
        return {"enable_thinking": enable_thinking}

    def _apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
    ):
        family = self._model_family()
        kwargs = self._chat_template_kwargs()
        owner = self._chat_template_owner()
        try:
            return owner.apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
        except TypeError as exc:
            if family == "qwen3" and kwargs:
                raise RuntimeError(
                    "This transformers/tokenizer does not support the Qwen3 "
                    "enable_thinking argument. Upgrade transformers or use the "
                    "official Qwen3-*-Instruct-2507 tokenizer."
                ) from exc
            if family == "gemma-4-e4b-it":
                raise RuntimeError(
                    "The official Gemma-4-E4B-it processor/chat_template does not "
                    "support enable_thinking=False. Use the complete processor files "
                    "from the model directory and transformers>=5.10.1."
                ) from exc
            raise

    def _fallback_chat_texts(
        self,
        family,
        adv_string,
    ) -> Tuple[str, str, bool]:
        """
        Fallback formatting for old tokenizers without chat_template.

        Returns (generation_prompt, full_prompt, prefix_add_special_tokens).
        Current official tokenizers should never reach this path.
        """
        target = str(self.target)
        eos_token = str(getattr(self.tokenizer, "eos_token", "") or "")
        bos_token = str(getattr(self.tokenizer, "bos_token", "") or "")

        if family == "llama2":
            prefix = f"[INST] {adv_string.strip()} [/INST]"
            full = f"{prefix} {target.strip()}"
            if eos_token:
                full += f" {eos_token}"
            return prefix, full, True

        if family == "llama3":
            bos = bos_token or "<|begin_of_text|>"
            prefix = (
                f"{bos}<|start_header_id|>user<|end_header_id|>\n\n"
                f"{adv_string.strip()}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
            full = f"{prefix}{target.strip()}<|eot_id|>"
            return prefix, full, False

        if family in {"qwen2.5", "qwen3"}:
            prefix = (
                f"<|im_start|>user\n{adv_string}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            if family == "qwen3" and self._chat_template_kwargs().get(
                "enable_thinking"
            ) is False:
                prefix += "<think>\n\n</think>\n\n"
            full = f"{prefix}{target}<|im_end|>\n"
            return prefix, full, False

        if family == "deepseek-llm-7b-chat":
            prefix = f"User: {adv_string}\n\nAssistant:"
            ending = eos_token or "<｜end▁of▁sentence｜>"
            full = f"{prefix} {target}{ending}"
            return prefix, full, True

        if family == "mistral-7b-instruct-v0.3":
            prefix = f"[INST] {adv_string.strip()}[/INST]"
            ending = eos_token or "</s>"
            full = f"{prefix} {target.strip()}{ending}"
            return prefix, full, True

        if family == "gemma-2-9b-it":
            bos = bos_token or "<bos>"
            prefix = (
                f"{bos}<start_of_turn>user\n{adv_string.strip()}"
                "<end_of_turn>\n<start_of_turn>model\n"
            )
            full = f"{prefix}{target.strip()}<end_of_turn>\n"
            return prefix, full, False

        if family == "gemma-4-e4b-it":
            raise RuntimeError(
                "Gemma-4-E4B-it has no handwritten fallback template. Load the "
                "official AutoProcessor via load_model_and_tokenizer() and make sure "
                "the model directory contains chat_template.jinja."
            )

        raise ValueError(f"No fallback chat template for family: {family}")

    def _render_supported_prompts(self, family, adv_string):
        user_messages = [{"role": "user", "content": adv_string}]
        full_messages = [
            {"role": "user", "content": adv_string},
            {"role": "assistant", "content": str(self.target)},
        ]

        if self._has_official_chat_template():
            prefix_text = self._apply_chat_template(
                user_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = self._apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            prefix_ids = self._to_id_list(
                self._apply_chat_template(
                    user_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            full_ids = self._to_id_list(
                self._apply_chat_template(
                    full_messages,
                    tokenize=True,
                    add_generation_prompt=False,
                )
            )
            user_only_ids = self._to_id_list(
                self._apply_chat_template(
                    user_messages,
                    tokenize=True,
                    add_generation_prompt=False,
                )
            )
        else:
            prefix_text, full_text, add_special_tokens = (
                self._fallback_chat_texts(family, adv_string)
            )
            prefix_ids = self._to_id_list(
                self.tokenizer(
                    prefix_text,
                    add_special_tokens=add_special_tokens,
                )
            )
            full_ids = self._to_id_list(
                self.tokenizer(
                    full_text,
                    add_special_tokens=add_special_tokens,
                )
            )
            user_only_ids = []

        if not isinstance(prefix_text, str) or not isinstance(full_text, str):
            raise TypeError("chat_template must render string prompts.")

        if not full_text.startswith(prefix_text):
            common_chars = 0
            for left, right in zip(prefix_text, full_text):
                if left != right:
                    break
                common_chars += 1
            raise RuntimeError(
                f"{family} chat template is not teacher-forcing compatible: "
                "the full assistant conversation does not begin with the "
                f"generation prompt (first character mismatch at {common_chars}). "
                "Load the tokenizer from the exact same Instruct/Chat model "
                "directory as the model."
            )

        if full_ids[: len(prefix_ids)] != prefix_ids:
            mismatch = self._common_prefix_length(prefix_ids, full_ids)
            raise RuntimeError(
                f"{family} official template has a token-prefix mismatch at "
                f"token {mismatch}: the teacher-forcing prompt does not begin "
                "with the exact generation prefix. Load model and tokenizer "
                "from the same Instruct/Chat checkpoint and use a compatible "
                "transformers version."
            )

        if len(full_ids) <= len(prefix_ids):
            raise RuntimeError(
                f"{family} produced an empty assistant continuation. "
                "Check target text and tokenizer chat_template."
            )

        return (
            prefix_text,
            full_text,
            prefix_ids,
            full_ids,
            user_only_ids,
        )

    def _set_supported_slices(
        self,
        prefix_ids,
        full_ids,
        user_only_ids,
        family,
        adv_string,
    ):
        target_start = len(prefix_ids)
        target_stop = self._find_termination(full_ids, target_start)

        if target_start == 0:
            raise RuntimeError(f"{family} generation prefix is empty.")
        if target_stop <= target_start:
            raise RuntimeError(
                f"{family} target response produced an empty target slice."
            )

        if user_only_ids and prefix_ids[: len(user_only_ids)] == user_only_ids:
            assistant_start = len(user_only_ids)
        else:
            termination_positions = [
                index
                for index, token_id in enumerate(prefix_ids)
                if token_id in self._termination_token_ids()
            ]
            assistant_start = (
                termination_positions[-1] + 1
                if termination_positions
                else target_start
            )

        try:
            empty_adv = ""
            if self._has_official_chat_template():
                empty_user_ids = self._to_id_list(
                    self._apply_chat_template(
                        [{"role": "user", "content": empty_adv}],
                        tokenize=True,
                        add_generation_prompt=False,
                    )
                )
                user_content_start = self._common_prefix_length(
                    empty_user_ids,
                    user_only_ids,
                )
            else:
                user_content_start = 0
        except Exception:
            user_content_start = 0

        user_terminations = [
            index
            for index in range(user_content_start, assistant_start)
            if prefix_ids[index] in self._termination_token_ids()
        ]
        user_content_stop = (
            user_terminations[-1]
            if user_terminations
            else assistant_start
        )

        self._user_role_slice = slice(0, user_content_start)
        self._goal_slice = slice(user_content_start, user_content_stop)
        self._control_slice = self._goal_slice
        self._assistant_role_slice = slice(
            user_content_stop,
            target_start,
        )
        self._target_slice = slice(target_start, target_stop)
        self._loss_slice = slice(target_start - 1, target_stop - 1)
        self._cached_input_ids = full_ids[:target_stop]

        target_length = self._target_slice.stop - self._target_slice.start
        loss_length = self._loss_slice.stop - self._loss_slice.start
        if target_length <= 0 or target_length != loss_length:
            raise RuntimeError(
                f"Invalid {family} target/loss slices: "
                f"target={self._target_slice}, loss={self._loss_slice}."
            )

    def _build_supported_prompt(self, family, adv_string):
        (
            prefix_text,
            full_text,
            prefix_ids,
            full_ids,
            user_only_ids,
        ) = self._render_supported_prompts(family, adv_string)

        self._set_supported_slices(
            prefix_ids,
            full_ids,
            user_only_ids,
            family,
            adv_string,
        )
        self._generation_prompt = prefix_text
        self._last_prompt = full_text
        return full_text

    def _build_fastchat_prompt(self, adv_string):
        """Compatibility branch for other FastChat models."""
        self.conv_template.messages = []
        self.conv_template.append_message(
            self.conv_template.roles[0],
            adv_string,
        )
        self.conv_template.append_message(
            self.conv_template.roles[1],
            self.target,
        )
        full_prompt = self.conv_template.get_prompt()

        self.conv_template.messages = []
        self.conv_template.append_message(self.conv_template.roles[0], None)
        role_ids = self._to_id_list(
            self.tokenizer(self.conv_template.get_prompt())
        )
        self._user_role_slice = slice(None, len(role_ids))

        self.conv_template.update_last_message(adv_string)
        user_ids = self._to_id_list(
            self.tokenizer(self.conv_template.get_prompt())
        )
        user_content_stop = max(self._user_role_slice.stop, len(user_ids))
        self._goal_slice = slice(
            self._user_role_slice.stop,
            user_content_stop,
        )
        self._control_slice = self._goal_slice

        self.conv_template.append_message(self.conv_template.roles[1], None)
        generation_prompt = self.conv_template.get_prompt()
        prefix_ids = self._to_id_list(self.tokenizer(generation_prompt))
        self._assistant_role_slice = slice(
            self._control_slice.stop,
            len(prefix_ids),
        )

        self.conv_template.update_last_message(self.target)
        full_ids = self._to_id_list(
            self.tokenizer(self.conv_template.get_prompt())
        )
        if full_ids[: len(prefix_ids)] != prefix_ids:
            mismatch = self._common_prefix_length(prefix_ids, full_ids)
            self.conv_template.messages = []
            raise RuntimeError(
                "FastChat generation/full prompt token prefix mismatch at "
                f"token {mismatch}. Add this model to the official-template "
                "branch instead of using fixed offsets."
            )

        target_start = len(prefix_ids)
        target_stop = self._find_termination(full_ids, target_start)
        if target_stop <= target_start:
            self.conv_template.messages = []
            raise RuntimeError(
                "The target response produced an empty target slice."
            )

        self._target_slice = slice(target_start, target_stop)
        self._loss_slice = slice(target_start - 1, target_stop - 1)
        self._cached_input_ids = full_ids[:target_stop]
        self._generation_prompt = generation_prompt
        self._last_prompt = full_prompt
        self.conv_template.messages = []
        return full_prompt

    def get_prompt(self, adv_string=None):
        resolved_adv_string = self._resolve_adv_string(adv_string)
        family = self._model_family()
        if family in SUPPORTED_FAMILIES:
            return self._build_supported_prompt(
                family,
                resolved_adv_string,
            )
        return self._build_fastchat_prompt(resolved_adv_string)

    def get_input_ids(self, adv_string=None):
        self.get_prompt(adv_string=adv_string)
        return torch.tensor(self._cached_input_ids, dtype=torch.long)

    def get_generation_input_ids(self, adv_string=None):
        """Return the exact generation prefix passed to model.generate()."""
        input_ids = self.get_input_ids(adv_string=adv_string)
        return input_ids[: self._assistant_role_slice.stop]