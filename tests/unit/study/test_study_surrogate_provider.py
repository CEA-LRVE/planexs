"""Unit tests for `StudySurrogateProvider`, what a study hands an analysis so that it can ask
for a surrogate (roadmap task P7-11, specification 5.10, 5.13).
"""

from __future__ import annotations

import pytest

from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.study.StudySurrogateProvider import StudySurrogateProvider
from planexs.surrogates.Surrogate import Surrogate


def stub() -> Surrogate:
    """A stand-in: the provider only passes the object through, so it is never inspected."""
    return object()  # type: ignore[return-value]


class TestWhatItDoes:
    def test_it_gives_what_the_function_gives(self) -> None:
        surrogate = stub()

        assert StudySurrogateProvider(lambda: surrogate).surrogate() is surrogate

    def test_it_asks_the_function_each_time_so_the_study_s_cache_decides_about_refitting(
        self,
    ) -> None:
        calls: list[int] = []

        def fit() -> Surrogate:
            calls.append(1)
            return stub()

        provider = StudySurrogateProvider(fit)
        provider.surrogate()
        provider.surrogate()

        assert len(calls) == 2

    def test_it_does_not_ask_until_it_is_asked(self) -> None:
        calls: list[int] = []

        StudySurrogateProvider(lambda: calls.append(1) or stub())

        assert calls == []

    @pytest.mark.parametrize(
        "error", [ModelNotReadyError("too few trials"), ConfigError("no surrogate")]
    )
    def test_what_the_study_raises_reaches_the_analysis_unchanged(
        self, error: Exception
    ) -> None:
        def fit() -> Surrogate:
            raise error

        with pytest.raises(type(error)) as caught:
            StudySurrogateProvider(fit).surrogate()

        assert caught.value is error


class TestWhatItIs:
    def test_it_honours_the_provider_protocol(self) -> None:
        provider: SurrogateProvider = StudySurrogateProvider(stub)

        assert callable(provider.surrogate)

    def test_surrogate_is_a_method_and_not_a_property(self) -> None:
        # The first call can fit a model, so the name says it costs something.
        assert callable(StudySurrogateProvider(stub).surrogate)
        assert isinstance(StudySurrogateProvider.surrogate, type(lambda: None))

    def test_it_shows_an_analysis_nothing_but_the_method(self) -> None:
        public = [
            name for name in dir(StudySurrogateProvider(stub)) if not name.startswith("_")
        ]

        assert public == ["surrogate"]
