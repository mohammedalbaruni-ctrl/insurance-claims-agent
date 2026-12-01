"""Chat model factory.

Production path: a local model served by Ollama (default qwen3.5:4b, which
supports tool calling). Tests use ScriptedChatModel instead, so CI needs no model.
"""
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def get_chat_model(settings) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(model=settings.chat_model, base_url=settings.ollama_base_url, temperature=0)


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written replies in order. Lets tests drive the graph
    through exact tool-calling paths without a real LLM."""

    replies: list[AIMessage]
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        if not self.replies:
            raise RuntimeError("ScriptedChatModel ran out of replies")
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])
