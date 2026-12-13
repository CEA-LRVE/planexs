"""What a study gives an analysis so that it can ask for a surrogate."""

from __future__ import annotations

from collections.abc import Callable

from planexs.surrogates.Surrogate import Surrogate


class StudySurrogateProvider:
    """The `SurrogateProvider` that a study hands to the analyses it runs (specification
    5.10, 5.13).

    An analysis asks for the model through `surrogate()` and through nothing else: this object
    holds one function and exposes one method, so an analysis is not handed the study, which
    it must never change ("an analysis never mutates the study"). The function is the
    study's own, so the surrogate that comes back is the one the study keeps in its cache: the
    policy's, or the one fitted on the configuration the caller chose. Several analyses that
    ask in a row share one fit, and one that does not ask pays for none.

    Args:
        fit: Gives the surrogate fitted to the history the analysis is run on. It is called
            each time the analysis asks, and the study's cache makes a second call cheap.
    """

    def __init__(self, fit: Callable[[], Surrogate]) -> None:
        """Keeps the function that fits, or fetches from the cache, the surrogate."""
        self._fit = fit

    def surrogate(self) -> Surrogate:
        """The surrogate fitted to the history of the study the analysis is run on.

        It is a method, not a property, because the first call can fit a model
        (specification 10.2).

        Returns:
            The fitted surrogate.

        Raises:
            ModelNotReadyError: if the study holds too few completed trials to fit one.
            ConfigError: if the study has no surrogate to give (random search, with none
                chosen for the analysis).
        """
        return self._fit()
