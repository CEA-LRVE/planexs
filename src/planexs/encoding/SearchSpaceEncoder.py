"""Maps a planexs `SearchSpace` to and from the unit-cube tensors a GP works on."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch
from torch import Tensor
from torch.quasirandom import SobolEngine

from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.SearchSpace import SearchSpace
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.parameterEncodingRegistry import (
    parameterEncodingRegistry,
)
from planexs.encoding.ParameterEncoding import LevelValue, ParameterEncoding
from planexs.encoding.torch_runtime import torchDtype
from planexs.encoding.UniformDraw import UniformDraw


class SearchSpaceEncoder:
    """Encodes a `SearchSpace` into the unit cube `[0, 1]^d` and decodes points
    of it back into parameter dictionaries.

    The surrogate model and the acquisition function both work on this
    encoding, so they never need to know about log scales, integer grids, or
    categorical values.

    How a parameter is laid out is the business of its type: the encoder makes the
    encoding rule registered under the type's name in the `parameter_encoding` kind
    (specification 5.5) and asks it. The encoder names no parameter class, so a plugin's
    type is encoded like a built-in one, and the docstring of each rule says what its
    layout is. For the encoder, a parameter is one of three things:

    - Searched: its rule has one column or more, and `encodings` publishes their layout.
      A rule may say that its columns relax ordered discrete values
      (`is_discrete_ordinal`), which `snapColumns`/`decode` round, or that they cannot be
      relaxed (`n_categories`), in which case the acquisition layer enumerates them.
    - Constant: its rule has no column. It is not searched, and `decode` reports its value.
    - Computed (`Parameter.is_computed`): it has no column either. `decode` computes its
      value from those of other parameters, as its rule says (`input_names`,
      `computeNumber`, `readNumber`). A computed parameter may use another one.

    Conditional parameters (those that a value of another one switches on,
    `Parameter.activations`) are encoded as ordinary columns (the model sees the
    flattened space), and a trial that lacks an inactive parameter is encoded with
    the neutral value of its rule. `decode` removes the parameters that are inactive
    given the chosen values, because Ax rejects a parameterization that contains them.

    Every tensor the encoder builds has the floating-point type of the runtime settings
    (`dtype`), `float64` unless the settings say otherwise. A `float32` encoder rounds a
    real value to single precision, so encoding then decoding it returns it only to about
    seven significant digits, also on a real-valued grid whose step is not a power of two
    (a step of 0.1 gives 0.300000011921 for 0.3). Integers, choices and booleans still come
    back exactly, as long as a range has far fewer levels than single precision can tell
    apart (about sixteen million).

    The decisions that a caller could reasonably want to take differently (what an unset
    `is_ordered` means, how many rounding combinations are listed, the tolerance of the grid
    arithmetic, the draws allowed for a random subset of categorical assignments) are the
    fields of `EncoderConfig` and are not written in this file (specification 3.4). The only
    numbers left in it are structural, and carry a `# structural:` marker.

    Args:
        search_space: The space to encode.
        runtime: The runtime settings, which choose the floating-point type of the encoded
            tensors. `None` means `RuntimeConfig()`, the defaults of the schema.
        config: The policy values of the encoder. `None` means `EncoderConfig()`, the
            defaults of the schema.

    Raises:
        ValueError: if the space has no searched parameter, a computed parameter uses a
            name that is not in the space, or a rule refuses its parameter (an integer
            range with no integer inside its bounds, a computed value of type `"str"`).
        TypeError: if a parameter's type has no registered encoding rule, or the rule of a
            computed parameter has columns.
        ConfigError: if torch has no floating-point type of the name the runtime gives,
            or an encoding rule has a setting without a default.
    """

    def __init__(
        self,
        search_space: SearchSpace,
        runtime: RuntimeConfig | None = None,
        config: EncoderConfig | None = None,
    ) -> None:
        """Lays out the columns of `search_space`.

        Arguments and errors are described in the class docstring.
        """
        self._dtype = torchDtype(RuntimeConfig() if runtime is None else runtime)
        self._config = EncoderConfig() if config is None else config
        self._search_space = search_space
        self._encodings: list[ParameterEncoding] = []
        #: The encoding rule of each searched parameter, by name.
        self._rules: dict[str, AbstractParameterEncodingRule[Any]] = {}
        self._fixed_values: dict[str, LevelValue] = {}
        #: The rule of each computed parameter, by name, in declaration order.
        self._computed: dict[str, AbstractParameterEncodingRule[Any]] = {}
        #: The parameters whose values switch others on, and the names of those others.
        self._activating: list[Parameter] = []
        self._dependent_names: set[str] = set()

        all_names = search_space.parameter_names
        column = 0
        for parameter in search_space.parameters:
            activations = parameter.activations()
            if activations:
                self._activating.append(parameter)
                for names in activations.values():
                    self._dependent_names.update(names)
            rule = self._makeRule(parameter)
            if parameter.is_computed:
                _checkComputedRule(rule, all_names)
                self._computed[parameter.name] = rule
                continue
            if rule.n_columns == 0:
                empty = torch.zeros(0, dtype=self._dtype)
                self._fixed_values[parameter.name] = rule.decode(empty)
                continue
            # The record says what the rule says, so that the two cannot disagree.
            encoding = replace(rule.describeLayout(column), ordinal=rule.is_discrete_ordinal)
            self._rules[parameter.name] = rule
            self._encodings.append(encoding)
            column += encoding.n_columns

        self._n_columns = column
        if column == 0:
            raise ValueError(
                "The search space has no searched parameter (every parameter is constant "
                "or computed), so there is nothing to optimize."
            )
        self._by_name = {encoding.name: encoding for encoding in self._encodings}
        self._range_encodings = [e for e in self._encodings if e.kind == "range"]

    def _makeRule(self, parameter: Parameter) -> AbstractParameterEncodingRule[Any]:
        """Makes the encoding rule registered for the type of a parameter.

        The rule's configuration is its schema's defaults: nothing sets the settings of a
        rule yet.

        Args:
            parameter: The parameter to encode.

        Returns:
            The rule.

        Raises:
            TypeError: if no rule is registered under the parameter's type name.
        """
        type_name = parameter.toDict().get("type")
        if type_name not in parameterEncodingRegistry():
            raise TypeError(
                f"No encoding is defined for parameter kind {type(parameter).__name__!r} "
                f"(parameter {parameter.name!r}): no rule is registered as {type_name!r} "
                "in the 'parameter_encoding' kind. The module "
                f"{type(parameter).__module__!r}, which defines the parameter type, or "
                "its plugin has to register one with registerParameterEncoding."
            )
        resolved = resolveComponent(parameterEncodingRegistry(), {"type": type_name})
        rule: AbstractParameterEncodingRule[Any] = resolved.entry.builder(
            resolved.config, parameter, self._config, self._dtype
        )
        return rule

    @property
    def dtype(self) -> torch.dtype:
        """The floating-point type of every tensor this encoder builds (stored value,
        snake_case).
        """
        return self._dtype

    @property
    def config(self) -> EncoderConfig:
        """The policy values this encoder was built with (stored value, snake_case)."""
        return self._config

    @property
    def n_columns(self) -> int:
        """Number of columns of an encoded point (stored value, snake_case)."""
        return self._n_columns

    @property
    def encodings(self) -> list[ParameterEncoding]:
        """The per-parameter layout, in column order (a copy of a held list)."""
        return list(self._encodings)

    @property
    def unit_bounds(self) -> Tensor:
        """A `2 x d` tensor of lower and upper bounds: zeros and ones (cheap
        to build, snake_case).
        """
        return torch.stack(
            [
                torch.zeros(self._n_columns, dtype=self._dtype),
                torch.ones(self._n_columns, dtype=self._dtype),
            ]
        )

    @property
    def range_names(self) -> list[str]:
        """Names of the parameters whose layout is a range (of any type whose rule
        says so), in the column order `rawRangeValues` uses (cheap, snake_case).
        """
        return [encoding.name for encoding in self._range_encodings]

    @property
    def numeric_fixed_values(self) -> dict[str, float]:
        """Values of the constant parameters that are numeric, for use as
        constants in constraint expressions (cheap, snake_case).
        """
        return {
            name: float(value)
            for name, value in self._fixed_values.items()
            if not isinstance(value, str)
        }

    def getEncoding(self, name: str) -> ParameterEncoding | None:
        """Returns the encoding of the searched parameter `name`, or `None` if
        it is not searched (unknown, constant, or computed).
        """
        return self._by_name.get(name)

    def encodeParameters(self, parameters: Mapping[str, LevelValue]) -> Tensor:
        """Encodes one parameterization (e.g. a `LegacyTrial.parameters`).

        Args:
            parameters: Parameter name to value. A parameter that is inactive
                because of `dependent_parameters` may be absent.

        Returns:
            A tensor of shape `(d,)` in `[0, 1]`.

        Raises:
            ValueError: if a searched, non-conditional parameter is missing, or
                a choice value is not among the parameter's levels.
        """
        row = torch.zeros(self._n_columns, dtype=self._dtype)
        for encoding in self._encodings:
            rule = self._rules[encoding.name]
            if encoding.name in parameters:
                row[_columnsOf(encoding)] = rule.encodeValue(parameters[encoding.name])
            elif encoding.name in self._dependent_names:
                row[_columnsOf(encoding)] = rule.neutralValue()
            else:
                raise ValueError(
                    f"Parameterization {dict(parameters)!r} is missing the parameter "
                    f"{encoding.name!r}."
                )
        return row

    def decode(self, x: Tensor) -> dict[str, LevelValue]:
        """Decodes one encoded point into a parameterization Ax accepts.

        The point is first snapped (grid ranges and ordered choices rounded,
        categorical blocks resolved to their largest entry). Constant values are
        included, computed parameters are computed, and parameters made inactive
        by `dependent_parameters` are left out.

        Args:
            x: A tensor of shape `(d,)`.

        Returns:
            Parameter name to value, in the search space's declaration order.
        """
        snapped = self.snapColumns(x.detach().to(self._dtype))
        chosen: dict[str, LevelValue] = {
            encoding.name: self._rules[encoding.name].readValue(snapped[_columnsOf(encoding)])
            for encoding in self._encodings
        }
        chosen.update(self._fixed_values)
        active = self._activeNames(chosen)

        computed = self._computeValues({n: v for n, v in chosen.items() if n in active})
        result: dict[str, LevelValue] = {}
        for parameter in self._search_space.parameters:
            if parameter.name in chosen and parameter.name in active:
                result[parameter.name] = chosen[parameter.name]
            elif parameter.name in computed:
                result[parameter.name] = computed[parameter.name]
        return result

    def snapColumns(self, x: Tensor) -> Tensor:
        """Rounds a (possibly relaxed) encoded point onto valid values.

        Continuous columns are clipped to `[0, 1]`, grid ranges and ordered
        choices are rounded to the nearest level (and re-encoded), and each
        categorical block is resolved to a single level.

        Args:
            x: A tensor of shape `(..., d)`.

        Returns:
            A new tensor of the same shape.
        """
        out = x.clone().clamp(0.0, 1.0)
        for encoding in self._encodings:
            columns = _columnsOf(encoding)
            out[..., columns] = self._rules[encoding.name].snap(out[..., columns])
        return out

    def sampleEncoded(
        self,
        n: int,
        seed: int | None = None,
        snap: bool = True,
        draw: UniformDraw | None = None,
    ) -> Tensor:
        """Draws `n` points of the space: by default space-filling (scrambled Sobol) ones.

        The raw points are drawn in the unit cube, one column per searched parameter, and
        each column is then turned into the encoding of its parameter. By default they come
        from a scrambled Sobol sequence seeded with `seed`, which is how the points of this
        method were always drawn and what the callers that predate designs rely on. A caller
        that wants other raw points (an unscrambled sequence, uniform draws) gives `draw`.

        Args:
            n: Number of points.
            seed: Seed of the Sobol scrambling. Ignored when `draw` is given: a draw owns its
                randomness (see `UniformDraw`).
            snap: Whether to round the points onto valid values (`snapColumns`).
                Leave `False` to get continuous relaxations, as constrained
                optimization needs for its starting points.
            draw: Draws the raw points, `draw(n, dimension)` with `dimension` the number of
                searched parameters. `None` means a scrambled Sobol sequence.

        Returns:
            A tensor of shape `(n, d)`.

        Raises:
            ValueError: if `draw` returns a tensor that does not have the shape
                `(n, dimension)`.
        """
        dimension = len(self._encodings)
        if draw is None:
            engine = SobolEngine(  # type: ignore[no-untyped-call]
                dimension=dimension, scramble=True, seed=seed
            )
            raw = engine.draw(n)
        else:
            raw = draw(n, dimension)
            if tuple(raw.shape) != (n, dimension):
                raise ValueError(
                    f"The draw returned a tensor of shape {tuple(raw.shape)}, but {n} points "
                    f"of {dimension} searched parameter(s) need the shape ({n}, {dimension})."
                )
        uniform = raw.to(self._dtype)
        points = torch.zeros(n, self._n_columns, dtype=self._dtype)
        for latent, encoding in enumerate(self._encodings):
            rule = self._rules[encoding.name]
            points[:, _columnsOf(encoding)] = rule.sample(uniform[:, latent])
        return self.snapColumns(points) if snap else points

    def rawRangeValues(self, x: Tensor) -> Tensor:
        """The natural (un-normalized) values of the parameters of `range_names`
        at encoded points, without rounding, and differentiable in `x`.

        Args:
            x: A tensor of shape `(..., d)`.

        Returns:
            A tensor of shape `(..., n_ranges)`, columns in `range_names` order.
        """
        if not self._range_encodings:
            return x.new_zeros(*x.shape[:-1], 0)
        return torch.stack(
            [
                self._rules[encoding.name].toNatural(x[..., _columnsOf(encoding)])
                for encoding in self._range_encodings
            ],
            dim=-1,
        )

    def roundingNeighbors(self, x: Tensor, max_ordinal: int | None = None) -> Tensor:
        """All ways of rounding the relaxed grid/ordered columns of `x` down or
        up (at most `2 ** max_ordinal` rows), with categorical blocks resolved.

        Rounding a relaxed optimum to the nearest grid point can leave a
        constrained region; this lists the neighbouring roundings so a
        feasible one can be picked.

        Args:
            x: A tensor of shape `(d,)`.
            max_ordinal: If more grid/ordered columns than this exist, only the
                nearest rounding is returned. `None` means the `max_ordinal_columns` of
                the encoder's `EncoderConfig`; a number overrides it for this call.

        Returns:
            A tensor of shape `(m, d)`, `m >= 1`.
        """
        limit = self._config.max_ordinal_columns if max_ordinal is None else max_ordinal
        base = self.snapColumns(x)
        ordinal = [e for e in self._encodings if e.is_discrete_ordinal]
        if not ordinal or len(ordinal) > limit:
            return base.unsqueeze(0)
        options = [self._rules[e.name].roundingNeighbors(x[_columnsOf(e)]) for e in ordinal]
        combinations = list(itertools.product(*options))
        rows = base.repeat(len(combinations), 1)
        for row_index, combination in enumerate(combinations):
            for encoding, values in zip(ordinal, combination, strict=True):
                rows[row_index, _columnsOf(encoding)] = values
        return rows

    def categoricalFixedFeatures(
        self, max_combinations: int, seed: int | None = None
    ) -> list[dict[int, float]]:
        """The categorical assignments to optimize over, as BoTorch
        `fixed_features_list` entries (column index to value).

        The parameters concerned are those whose rule has `n_categories`: the
        unordered choices, and any type whose columns cannot be relaxed. All
        combinations of their alternatives are returned when there are at most
        `max_combinations` of them; otherwise a uniform random subset of that
        size.

        Args:
            max_combinations: Cap on the number of assignments.
            seed: Seed of the random subset. The draws stop after
                `categorical_subset_attempts_factor * max_combinations` attempts (see
                `EncoderConfig`), so a subset can be smaller than the cap.

        Returns:
            One `{column: value}` dict per assignment; empty if the space has
            no unordered choice.
        """
        blocks = [
            (encoding.column, self._rules[encoding.name])
            for encoding in self._encodings
            if self._rules[encoding.name].n_categories
        ]
        if not blocks:
            return []
        sizes = [rule.n_categories for _, rule in blocks]
        total = math.prod(sizes)
        if total <= max_combinations:
            assignments: list[tuple[int, ...]] = list(
                itertools.product(*(range(k) for k in sizes))
            )
        else:
            generator = torch.Generator().manual_seed(0 if seed is None else seed)
            chosen: set[tuple[int, ...]] = set()
            attempts = 0
            max_attempts = self._config.categorical_subset_attempts_factor * max_combinations
            while len(chosen) < max_combinations and attempts < max_attempts:
                draw = tuple(int(torch.randint(k, (1,), generator=generator)) for k in sizes)
                chosen.add(draw)
                attempts += 1
            assignments = sorted(chosen)
        result: list[dict[int, float]] = []
        for assignment in assignments:
            fixed: dict[int, float] = {}
            for (column, rule), index in zip(blocks, assignment, strict=True):
                for offset, value in enumerate(rule.encodeCategory(index).tolist()):
                    fixed[column + offset] = value
            result.append(fixed)
        return result

    def _activeNames(self, chosen: Mapping[str, LevelValue]) -> set[str]:
        """Names of the parameters that are active given `chosen` values: those
        that are nobody's dependent, plus those that the chosen value of an active
        parameter switches on (`Parameter.activations`).
        """
        active = {name for name in self._search_space.parameter_names} - self._dependent_names
        changed = True
        while changed:
            changed = False
            for parameter in self._activating:
                if parameter.name not in active or parameter.name not in chosen:
                    continue
                switched_on = parameter.activations().get(chosen[parameter.name], ())
                for name in switched_on:
                    if name not in active:
                        active.add(name)
                        changed = True
        return active

    def _computeValues(self, values: Mapping[str, LevelValue]) -> dict[str, LevelValue]:
        """Computes the computed parameters from the values of the active ones.

        A computed parameter may use another computed one; one that uses a parameter absent
        from `values` (an inactive conditional one) is left out.

        Args:
            values: Active parameter name to value.

        Returns:
            Computed parameter name to its value, as its rule reads it.
        """
        environment = {
            name: torch.tensor(float(value), dtype=self._dtype)
            for name, value in values.items()
            if not isinstance(value, str)
        }
        computed: dict[str, LevelValue] = {}
        pending = list(self._computed.items())
        progressed = True
        while pending and progressed:
            progressed = False
            for entry in list(pending):
                name, rule = entry
                if not rule.input_names <= environment.keys():
                    continue
                number = float(rule.computeNumber(environment))
                environment[name] = torch.tensor(number, dtype=self._dtype)
                computed[name] = rule.readNumber(number)
                pending.remove(entry)
                progressed = True
        return computed


def _checkComputedRule(rule: AbstractParameterEncodingRule[Any], all_names: list[str]) -> None:
    """Checks that the rule of a computed parameter can be used in this search space.

    Args:
        rule: The rule of a parameter whose `is_computed` is `True`.
        all_names: The names of the parameters of the search space.

    Raises:
        TypeError: if the rule has columns: a computed parameter is not searched.
        ValueError: if the value is computed from a name that is not a parameter.
    """
    name = rule.parameter.name
    if rule.n_columns != 0:
        raise TypeError(
            f"The encoding rule {type(rule).__name__} of the computed parameter {name!r} "
            f"has {rule.n_columns} column(s): a computed parameter is not searched, so its "
            "rule must have none."
        )
    unknown = rule.input_names - set(all_names)
    if unknown:
        raise ValueError(
            f"Parameter {name!r} is computed from {sorted(unknown)!r}, which "
            f"{'is' if len(unknown) == 1 else 'are'} not among the available variables "
            f"{sorted(all_names)!r}."
        )


def _columnsOf(encoding: ParameterEncoding) -> slice:
    """The columns that a parameter occupies in an encoded point."""
    return slice(encoding.column, encoding.column + encoding.n_columns)
