from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.config.settings import settings
from src.factory.gemini_provider import GeminiProvider
from src.factory.openai_client_factory import OpenAIClientFactory
from src.factory.openai_provider import OpenAIProvider
from src.factory.provider_factory import ModelProviderFactory


def test_openai_provider_batches_and_orders_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    first_batch = [SimpleNamespace(index=index, embedding=[float(index)]) for index in reversed(range(100))]
    second_batch = [SimpleNamespace(index=0, embedding=[100.0])]
    create_embeddings = Mock(
        side_effect=[
            SimpleNamespace(data=first_batch),
            SimpleNamespace(data=second_batch),
        ]
    )
    client = SimpleNamespace(
        embeddings=SimpleNamespace(create=create_embeddings),
        responses=SimpleNamespace(create=Mock(return_value=SimpleNamespace(output_text="Answer"))),
    )
    monkeypatch.setattr(OpenAIClientFactory, "get_client", staticmethod(lambda: client))

    vectors = OpenAIProvider().embed_texts([f"text-{index}" for index in range(101)])
    answer = OpenAIProvider().generate_text("prompt")

    assert vectors == [[float(index)] for index in range(101)]
    assert create_embeddings.call_count == 2
    assert answer == "Answer"


def test_gemini_provider_uses_gemini_embedding_and_generation_apis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.models = SimpleNamespace(
                embed_content=Mock(
                    return_value=SimpleNamespace(
                        embeddings=[
                            SimpleNamespace(values=[1.0, 2.0]),
                            SimpleNamespace(values=[3.0, 4.0]),
                        ]
                    )
                ),
                generate_content=Mock(return_value=SimpleNamespace(text="Gemini answer")),
            )

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    client = FakeClient()
    monkeypatch.setattr(settings, "provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(GeminiProvider, "_client", Mock(return_value=client))

    provider = GeminiProvider()
    vectors = provider.embed_texts(["first", "second"])
    answer = provider.generate_text("prompt")

    assert vectors == [[1.0, 2.0], [3.0, 4.0]]
    assert client.models.embed_content.call_args.kwargs["model"] == settings.gemini_embedding_model
    assert client.models.embed_content.call_args.kwargs["contents"] == [["first"], ["second"]]
    assert client.models.generate_content.call_args.kwargs["model"] == settings.gemini_generation_model
    assert client.models.generate_content.call_args.kwargs["contents"] == "prompt"
    assert answer == "Gemini answer"


@pytest.mark.parametrize(
    ("provider_name", "expected_type"),
    [("openai", OpenAIProvider), ("gemini", GeminiProvider)],
)
def test_provider_factory_selects_configured_provider(
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    expected_type: type[OpenAIProvider] | type[GeminiProvider],
) -> None:
    monkeypatch.setattr(settings, "provider", provider_name)

    assert isinstance(ModelProviderFactory.get_provider(), expected_type)
