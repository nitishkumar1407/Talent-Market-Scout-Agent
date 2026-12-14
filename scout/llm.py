"""LLM access: provider-agnostic, structured output with retry + fallback model."""
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()


class StructuredOutputError(RuntimeError):
    pass


def get_model(name: str | None = None):
    return init_chat_model(name or os.getenv("SCOUT_MODEL", "groq:llama-3.3-70b-versatile"), temperature=0)


def get_tool_model(tools: list):
    """Model with the jobs tool bound: the MODEL decides which calls to make."""
    return get_model().bind_tools(tools)


def call_structured(schema, messages, tries: int = 2):
    """Pydantic-validated output. Retries on malformed output, then tries the fallback model."""
    names = [os.getenv("SCOUT_MODEL", "groq:llama-3.3-70b-versatile")]
    if os.getenv("SCOUT_FALLBACK_MODEL"):
        names.append(os.getenv("SCOUT_FALLBACK_MODEL"))
    errors = []
    for name in names:
        try:
            runnable = get_model(name).with_structured_output(schema)
        except Exception as e:
            errors.append(f"[{name}] could not start: {e}")
            continue
        for attempt in range(tries):
            try:
                out = runnable.invoke(messages)
                if out is not None:
                    if name != names[0]:
                        print(f"[fallback] {schema.__name__} was answered by {name}")
                    return out
                errors.append(f"[{name}] attempt {attempt + 1}: empty output")
            except Exception as e:
                errors.append(f"[{name}] attempt {attempt + 1}: {str(e)[:300]}")
    raise StructuredOutputError(f"{schema.__name__} failed. " + " | ".join(errors))