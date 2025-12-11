"""
ChatGPT LLM helper class mirroring the OllamaLLM interface.

Usage:
    from chatgpt_llm import ChatGPT
    llm = ChatGPT(api_key="sk-...", model="gpt-4o-mini")

Dependencies:
    pip install openai
"""

import json
from copy import deepcopy
from typing import Any, Dict, Generator, List, Optional, Union

from openai import APIError, OpenAI

Message = Dict[str, str]  # e.g. {"role": "user", "content": "Hello"}


class ChatGPT:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        default_settings: Optional[Dict[str, Any]] = None,
        base_url: Optional[str] = None,
    ):
        """
        api_key: OpenAI API key
        model: OpenAI model name (defaults to gpt-4o-mini)
        default_settings: mapping of default LLM settings (temperature, max_tokens, etc.)
        base_url: optional alternate endpoint (e.g., Azure/OpenAI-compatible proxy)
        """
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.default_settings: Dict[str, Any] = default_settings or {}
        self.conversation: List[Message] = []

    # ------------------------
    # Utilities
    # ------------------------
    def set_model_settings(self, **settings: Any) -> None:
        """Set/replace default LLM settings that will be forwarded to calls."""
        self.default_settings = settings.copy()

    def get_conversation(self) -> List[Message]:
        """Return a deep copy of the current main conversation."""
        return deepcopy(self.conversation)

    def clear_conversation(self) -> None:
        """Clear the stored main conversation."""
        self.conversation = []

    def save_conversation(self, filepath: str) -> None:
        """Save the main conversation to a JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.conversation, f, ensure_ascii=False, indent=2)

    def load_conversation(self, filepath: str) -> None:
        """Load main conversation from a JSON file (replaces current conversation)."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("Conversation file must contain a list of messages.")
        self.conversation = data

    # ------------------------
    # Helpers for message formatting
    # ------------------------
    @staticmethod
    def _normalize_context_to_messages(
        context: Optional[Union[str, List[Message]]],
        system: Optional[str] = None,
    ) -> List[Message]:
        out: List[Message] = []
        if system:
            out.append({"role": "system", "content": system})
        if context:
            if isinstance(context, list):
                out.extend(deepcopy(context))
            elif isinstance(context, str):
                out.append({"role": "system", "content": context})
            else:
                raise ValueError("context must be either None, a string, or a list of messages.")
        return out

    @staticmethod
    def _extract_content_from_resp(resp_obj: Any) -> str:
        """
        Extract assistant text from OpenAI chat response (streaming or non-streaming).
        """
        try:
            # streaming chunks
            if hasattr(resp_obj, "choices") and resp_obj.choices:
                choice = resp_obj.choices[0]
                if hasattr(choice, "delta") and choice.delta:
                    content = getattr(choice.delta, "content", None)
                    return content or ""
                if hasattr(choice, "message") and choice.message:
                    return getattr(choice.message, "content", "") or ""
        except Exception:
            pass
        if isinstance(resp_obj, dict):
            choices = resp_obj.get("choices") or []
            if choices:
                choice = choices[0]
                delta = choice.get("delta") or {}
                message = choice.get("message") or {}
                if "content" in delta:
                    return delta.get("content") or ""
                if "content" in message:
                    return message.get("content") or ""
        return str(resp_obj)

    # ------------------------
    # Single-shot generator (NOT touching main conversation)
    # ------------------------
    def generate(
        self,
        prompt: str,
        context: Optional[Union[str, List[Message]]] = None,
        system: Optional[str] = None,
        stream: bool = False,
        **call_kwargs: Any,
    ) -> Union[str, Generator[str, None, str]]:
        ctx_messages = self._normalize_context_to_messages(context=context, system=system)
        messages = ctx_messages + [{"role": "user", "content": prompt}]
        settings = {**self.default_settings, **call_kwargs}

        try:
            if stream:
                def _stream_gen():
                    assembled = ""
                    for chunk in self.client.chat.completions.create(
                        model=self.model, messages=messages, stream=True, **settings
                    ):
                        text = self._extract_content_from_resp(chunk)
                        assembled += text
                        yield text
                    return assembled

                return _stream_gen()
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, **settings
            )
            return self._extract_content_from_resp(resp)
        except APIError:
            raise
        except Exception:
            raise

    # ------------------------
    # Conversational chat (uses and updates main conversation)
    # ------------------------
    def chat(
        self,
        user_message: str,
        stream: bool = True,
        add_to_conversation: bool = True,
        system: Optional[str] = None,
        **call_kwargs: Any,
    ) -> Union[str, Generator[str, None, str]]:
        base_conv = deepcopy(self.conversation)
        system_and_ctx = self._normalize_context_to_messages(context=None, system=system)
        messages = base_conv + system_and_ctx + [{"role": "user", "content": user_message}]
        settings = {**self.default_settings, **call_kwargs}

        try:
            if stream:
                def _stream_gen():
                    assembled = ""
                    try:
                        for chunk in self.client.chat.completions.create(
                            model=self.model, messages=messages, stream=True, **settings
                        ):
                            text = self._extract_content_from_resp(chunk)
                            assembled += text
                            yield text
                    finally:
                        if add_to_conversation:
                            self.conversation.append({"role": "user", "content": user_message})
                            self.conversation.append({"role": "assistant", "content": assembled})
                    return assembled

                return _stream_gen()

            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, **settings
            )
            assistant_text = self._extract_content_from_resp(resp)
            if add_to_conversation:
                self.conversation.append({"role": "user", "content": user_message})
                self.conversation.append({"role": "assistant", "content": assistant_text})
            return assistant_text
        except APIError:
            raise
        except Exception:
            raise
