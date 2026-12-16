"""Claude as a PolyGym player (needs the Anthropic SDK: pip install "polygym[llm]").

    from polygym.llm import AnthropicLLM, LLMPolicy
    player = LLMPolicy(AnthropicLLM())                   # Claude Opus 5.5
    player = LLMPolicy(AnthropicLLM(effort="low"))       # faster and cheaper decisions

Credentials come from the environment, like any Anthropic SDK client: `ant auth login`, or ANTHROPIC_API_KEY.

Each decision is one Messages API request. The reply is constrained to the JSON schema the policy expects
(structured outputs), the fixed system prompt is marked for prompt caching, and the server-side refusal fallback
is on (`fallbacks="default"`; pass `fallbacks=None` to turn it off). Token usage is summed in `self.usage`.
"""
from .agent import REPLY_SCHEMA

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMRefusal(RuntimeError):
    """The model declined the request (stop_reason "refusal")."""


class AnthropicLLM:
    """A callable `llm(system, prompt) -> str` backed by the Claude Messages API.

    model: a Claude model id (default claude-opus-5-5).
    effort: "low" | "medium" | "high" | "xhigh" | "max" (output_config.effort): how much the model thinks
        before each move. Lower is faster and cheaper.
    max_tokens: cap on one reply, thinking included.
    fallbacks: server-side refusal fallback mode ("default"), or None to disable it.
    client: an `anthropic.Anthropic` client to use (default: a new one configured from the environment).
    """

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", max_tokens: int = 16000,
                 fallbacks="default", client=None):
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise ImportError('the Claude player needs the Anthropic SDK: pip install "polygym[llm]"') from e
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}

    def __call__(self, system: str, prompt: str) -> str:
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": REPLY_SCHEMA}},
        )
        if self.fallbacks is not None:
            response = self.client.beta.messages.create(betas=[FALLBACK_BETA], extra_body={"fallbacks": self.fallbacks},
                                                        **kwargs)
        else:
            response = self.client.messages.create(**kwargs)
        self._count(response)
        if response.stop_reason == "refusal":
            raise LLMRefusal(f"the model declined: {getattr(response, 'stop_details', None)}")
        texts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        if not texts:
            raise RuntimeError(f"no text in the reply (stop_reason {response.stop_reason!r})")
        return texts[-1]

    def _count(self, response):
        u = getattr(response, "usage", None)
        self.usage["requests"] += 1
        if u is None:
            return
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens"):
            self.usage[k] += int(getattr(u, k, 0) or 0)
