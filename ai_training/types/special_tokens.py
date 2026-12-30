"""Fixed 0..63 special-token table shared across all training and inference stages."""

from __future__ import annotations

from dataclasses import dataclass

SPECIAL_TOKEN_LITERALS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|ctrl_4|>",
    "<|ctrl_5|>",
    "<|ctrl_6|>",
    "<|ctrl_7|>",
    "<|system_start|>",
    "<|system_end|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|role_14|>",
    "<|role_15|>",
    "<|think_start|>",
    "<|think_end|>",
    "<|think_18|>",
    "<|think_19|>",
    "<|think_20|>",
    "<|think_21|>",
    "<|think_22|>",
    "<|think_23|>",
    "<|tool_start|>",
    "<|tool_end|>",
    "<|output_start|>",
    "<|output_end|>",
    "<|tool_def_start|>",
    "<|tool_def_end|>",
    "<|tool_30|>",
    "<|tool_31|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|file_sep|>",
    "<|repo_name|>",
    "<|code_37|>",
    "<|code_38|>",
    "<|code_39|>",
    "<|code_40|>",
    "<|code_41|>",
    "<|code_42|>",
    "<|code_43|>",
    "<|code_44|>",
    "<|code_45|>",
    "<|code_46|>",
    "<|code_47|>",
    "<|reserved_48|>",
    "<|reserved_49|>",
    "<|reserved_50|>",
    "<|reserved_51|>",
    "<|reserved_52|>",
    "<|reserved_53|>",
    "<|reserved_54|>",
    "<|reserved_55|>",
    "<|reserved_56|>",
    "<|reserved_57|>",
    "<|reserved_58|>",
    "<|reserved_59|>",
    "<|reserved_60|>",
    "<|reserved_61|>",
    "<|reserved_62|>",
    "<|reserved_63|>",
)


@dataclass(frozen=True)
class SpecialTokenTable:
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    system_start_id: int = 8
    system_end_id: int = 9
    user_start_id: int = 10
    user_end_id: int = 11
    assistant_start_id: int = 12
    assistant_end_id: int = 13
    think_start_id: int = 16
    think_end_id: int = 17
    tool_start_id: int = 24
    tool_end_id: int = 25
    output_start_id: int = 26
    output_end_id: int = 27
    tool_def_start_id: int = 28
    tool_def_end_id: int = 29
    fim_prefix_id: int = 32
    fim_middle_id: int = 33
    fim_suffix_id: int = 34
    file_sep_id: int = 35
    repo_name_id: int = 36
    content_min_id: int = 64
    special_token_version: int = 1
    literals: tuple[str, ...] = SPECIAL_TOKEN_LITERALS
