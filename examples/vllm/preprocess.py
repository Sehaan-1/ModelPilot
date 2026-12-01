"""vLLM preprocessing module for ModelPilot.

Contract: ``Preprocess.load()`` must return a dict with both ``"vllm_model_config"``
and ``"chat_settings"`` keys (validated at endpoint startup). Engine-level arguments
are passed via the ``VLLM_ENGINE_ARGS`` environment variable. See readme.md in this
directory for the full contract.
"""
from typing import Any, Optional, List, Callable, Union


class Preprocess:
    """Instantiated once per worker by the ModelPilot inference service; wraps every request."""

    def __init__(self):
        """One-time worker state (never per request)."""
        self.model_endpoint = None

    def load(self, local_file_name: str) -> Optional[Any]:  # noqa
        model_config = {
            "lora_modules": None,  # [LoRAModulePath(name=a, path=b)]
            "prompt_adapters": None,  # [PromptAdapterPath(name=a, path=b)]
            "response_role": "assistant",
            "chat_template": None,
            "return_tokens_as_token_ids": False,
            "max_log_len": None,
        }
        chat_options = {
            "reasoning_parser": None,
            "enable_auto_tools": False,
            "expand_tools_even_if_tool_choice_none": False,
            "tool_parser": None,
            "enable_prompt_tokens_details": False,
            "enable_force_include_usage": False,
            "chat_template_content_format": "auto",
        }
        return {
            "vllm_model_config": model_config,
            "chat_settings": chat_options,
        }

    def remove_extra_system_prompts(self, messages: List) -> List:
        system_indices = []
        for idx, message in enumerate(messages):
            if message["role"] == "system":
                system_indices.append(idx)
            else:
                break
        if len(system_indices) > 1:
            last_system_idx = system_indices[-1]
            messages = [
                message for idx, message in enumerate(messages)
                if message["role"] != "system" or idx == last_system_idx
            ]
        return messages

    async def preprocess(
        self,
        body: Union[bytes, dict],
        state: dict,
        collect_custom_statistics_fn: Optional[Callable[[dict], None]],
    ) -> Any:  # noqa
        if "messages" in body["request"]:
            body["request"]["messages"] = self.remove_extra_system_prompts(body["request"]["messages"])
        return body
