"""All LLM configuration lives here: providers, models, keys and error messages."""
import json
import os
import re
from typing import TypeVar

import openai
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

PROVIDERS = {
    "groq": {"label": "Groq (free)", "key": "GROQ_API_KEY", "model_key": "GROQ_MODEL", "model": "openai/gpt-oss-120b"},
    "huggingface": {"label": "HuggingFace", "key": "HF_TOKEN", "model_key": "HF_MODEL", "model": "openai/gpt-oss-120b"},
    "openai": {"label": "OpenAI", "key": "OPENAI_API_KEY", "model_key": "OPENAI_MODEL", "model": "gpt-6-luna"},
}
Schema = TypeVar("Schema", bound=BaseModel)


class LLMError(Exception):
    """An LLM problem with a message that is safe and useful to show to the user."""


def default_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "huggingface").strip().lower()
    return provider if provider in PROVIDERS else "huggingface"


def provider_status(provider: str) -> dict:
    settings = PROVIDERS[provider]
    return {
        "label": settings["label"],
        "key_name": settings["key"],
        "configured": bool(os.getenv(settings["key"], "").strip()),
        "model": os.getenv(settings["model_key"], "").strip() or settings["model"],
    }


def get_llm(provider: str) -> ChatOpenAI:
    status = provider_status(provider)
    if not status["configured"]:
        raise LLMError(f"{status['label']} is not configured. Add {status['key_name']} to the .env file and restart the app.")
    options = {"model": status["model"], "api_key": os.environ[status["key_name"]].strip(), "timeout": 90, "max_retries": 2}
    if provider == "huggingface":
        # HuggingFace Inference Providers expose an OpenAI-compatible endpoint.
        return ChatOpenAI(base_url="https://router.huggingface.co/v1", temperature=0, **options)
    if provider == "groq":
        # The free plan allows few tokens per minute. Groq says how long to wait, so retry instead of failing.
        return ChatOpenAI(base_url="https://api.groq.com/openai/v1", temperature=0, **{**options, "max_retries": 6})
    # Current OpenAI models need the Responses API to combine reasoning with tools.
    return ChatOpenAI(use_responses_api=True, **options)


def bind_tools(llm, tools: list):
    # The Responses API would otherwise rewrite our tool schemas and make optional arguments required.
    return llm.bind_tools(tools, strict=False) if getattr(llm, "use_responses_api", False) else llm.bind_tools(tools)


def call_llm(llm, messages: list):
    """Invoke the model and turn provider errors into clear messages."""
    try:
        return llm.invoke(messages)
    except (openai.AuthenticationError, openai.PermissionDeniedError) as error:
        raise LLMError("The LLM provider rejected the API key. Check that it is valid and has inference permission.") from error
    except openai.RateLimitError as error:
        raise LLMError("The LLM provider's rate limit or quota was reached. Wait a moment or check your plan, then try again.") from error
    except openai.NotFoundError as error:
        raise LLMError("The configured model was not found. Check GROQ_MODEL, HF_MODEL or OPENAI_MODEL in the .env file.") from error
    except openai.APITimeoutError as error:
        raise LLMError("The LLM provider took too long to answer. Please try again.") from error
    except openai.APIConnectionError as error:
        raise LLMError("The LLM provider could not be reached. Check your internet connection.") from error
    except openai.APIStatusError as error:
        if error.status_code == 402:
            raise LLMError("Your HuggingFace inference credits are used up. Add credits or switch provider.") from error
        if error.status_code == 413:
            raise LLMError("The request was too large for this model or plan. Try a more specific question, fewer columns or another provider.") from error
        raise LLMError(f"The LLM provider returned an error (HTTP {error.status_code}). Please try again.") from error
    except openai.OpenAIError as error:
        raise LLMError("The LLM request failed. Please try again.") from error


def ask_json(llm, schema: type[Schema], system: str, user: str) -> Schema:
    """Ask for an answer in a fixed structure. Plain JSON prompting works with every provider."""
    instructions = (f"{system}\n\nReply with one JSON object only, no other text. It must follow this JSON schema:\n"
                    f"{json.dumps(schema.model_json_schema())}")
    messages = [SystemMessage(instructions), HumanMessage(user)]
    for _ in range(2):  # one attempt plus one correction
        reply = call_llm(llm, messages)
        try:
            return schema.model_validate_json(_extract_json(reply.text))
        except (ValidationError, ValueError) as error:
            messages += [reply, HumanMessage(f"That was not valid: {str(error)[:600]}\nReply again with the corrected JSON object only.")]
    raise LLMError("The model did not return a usable answer. Try rephrasing the question or using a larger model.")


def _extract_json(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object found")
    return text[start:end + 1]
