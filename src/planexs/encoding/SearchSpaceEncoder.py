"""Maps a planexs `SearchSpace` to and from the unit-cube tensors a GP works on."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from typing import Any, assert_never

import torch
from torch import Tensor
from torch.quasirandom import SobolEngine

from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.constraints.validateExpression import validateExpression
from planexs.domain.parameters.Choice import Choice
from planexs.domain.parameters.Derived import Derived
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.SearchSpace import SearchSpace
from planexs.encoding.compileExpression import compileExpression
from planexs.encoding.EncoderConfig import ChoiceOrderingRule, EncoderConfig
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
    (specification 5.5) and asks it. A plugin's type is encoded like a built-in one. Two
    built-in types are still handled here, until they are ported:

    - A `Choice` with an order (`is_ordered`, or unset and ordered by the rule
      `EncoderConfig.unset_choice_ordering`, which by default means more than two
      numeric values) is one column holding the rank of its value, relaxed and
      rounded like a grid.
    - An unordered `Choice` is a 0/1 column (two values) or a one-hot block.
      These are never relaxed: the acquisition layer enumerates them.
    - A `Choice` with a single value (`Fixed`) and a `Derived` parameter are not
      searched: they occupy no column, but `decode` still reports them. So is a
      parameter whose rule has no column.

    A `Range` is encoded by `RangeEncodingRule`: one column, linear or log scaled onto
    `[0, 1]`. An `int` range or one with a `step_size` is a grid: the encoding is a
    continuous relaxation that `snapColumns`/`decode` round onto the grid.

    Conditional parameters (`Choice.dependent_parameters`) are encoded as
    ordinary columns (the model sees the flattened space), and a trial that
    lacks an inactive parameter is encoded with that parameter's column at its
    midpoint. `decode` removes the parameters that are inactive given the
    chosen values, because Ax rejects a parameterization that contains them.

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
        ValueError: if the space has no searched parameter, an integer range
            with no integer inside its bounds, or a `Derived` parameter of
            type `"str"` (the custom layer can only compute numeric ones).
        TypeError: if a parameter's type has no registered encoding rule.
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
        #: The rules of the searched parameters that have a registered one, by name.
        self._rules: dict[str, AbstractParameterEncodingRule[Any]] = {}
        self._fixed_values: dict[str, LevelValue] = {}
        self._derived: list[tuple[Derived, frozenset[str], Callable[..., Tensor]]] = []
        self._choices_with_dependents: list[Choice] = []
        self._dependent_names: set[str] = set()

        all_names = search_space.parameter_names
        column = 0
        for parameter in search_space.parameters:
            type_name = parameter.toDict().get("type")
            if type_name in parameterEncodingRegistry():
                rule = self._makeRule(str(type_name), parameter)
                if rule.n_columns == 0:
                    empty = torch.zeros(0, dtype=self._dtype)
                    self._fixed_values[parameter.name] = rule.decode(empty)
                    continue
                encoding = rule.describeLayout(column)
                self._rules[parameter.name] = rule
            elif isinstance(parameter, Choice):
                if parameter.dependent_parameters:
                    self._choices_with_dependents.append(parameter)
                    for names in parameter.dependent_parameters.values():
                        self._dependent_names.update(names)
                if len(parameter.values) == 1:
                    self._fixed_values[parameter.name] = parameter.values[0]
                    continue
                encoding = _encodeChoice(parameter, column, self._config.unset_choice_ordering)
            elif isinstance(parameter, Derived):
                if parameter.parameter_type == "str":
                    raise ValueError(
                        f"Derived parameter {parameter.name!r} has parameter_type='str': "
                        "the custom acquisition layer can only compute numeric derived "
                        "parameters."
                    )
                function = compileExpression(parameter.expression, all_names)
                referenced = validateExpression(parameter.expression)
                self._derived.append((parameter, referenced, function))
                continue
            else:
                raise TypeError(
                    f"No encoding is defined for parameter kind {type(parameter).__name__!r} "
                    f"(parameter {parameter.name!r}): no rule is registered as {type_name!r} "
                    "in the 'parameter_encoding' kind. The module "
                    f"{type(parameter).__module__!r}, which defines the parameter type, or "
                    "its plugin has to register one with registerParameterEncoding."
                )
            self._encodings.append(encoding)
            column += encoding.n_columns

        self._n_columns = column
        if column == 0:
            raise ValueError(
                "The search space has no searched parameter (every parameter is Fixed or "
                "Derived), so there is nothing to optimize."
            )
        self._by_name = {encoding.name: encoding for encoding in self._encodings}
        self._range_encodings = [e for e in self._encodings if e.kind == "range"]

    def _makeRule(
        self, type_name: str, parameter: Parameter
    ) -> AbstractParameterEncodingRule[Any]:
        """Makes the encoding rule registered for a parameter type.

        The rule's configuration is its schema's defaults: nothing sets the settings of a
        rule yet.

        Args:
            type_name: The type name of the parameter, under which the rule is registered.
            parameter: The parameter to encode.

        Returns:
            The rule.
        """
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
        """Names of the parameters whose layout is a range (the `Range`s, and any
        type whose rule says so), in the column order `rawRangeValues` uses (cheap,
        snake_case).
        """
        return [encoding.name for encoding in self._range_encodings]

    @property
    def numeric_fixed_values(self) -> dict[str, float]:
        """Values of the `Fixed` parameters that are numeric, for use as
        constants in constraint expressions (cheap, snake_case).
        """
        return {
            name: float(value)
            for name, value in self._fixed_values.items()
            if not isinstance(value, str)
        }

    def getEncoding(self, name: str) -> ParameterEncoding | None:
        """Returns the encoding of the searched parameter `name`, or `None` if
        it is not searched (unknown, `Fixed`, or `Derived`).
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
            rule = self._rules.get(encoding.name)
            if encoding.name not in parameters:
                if encoding.name not in self._dependent_names:
                    raise ValueError(
                        f"Parameterization {dict(parameters)!r} is missing the parameter "
                        f"{encoding.name!r}."
                    )
                if rule is None:
                    _writeCenter(row, encoding)
                else:
                    row[_columnsOf(encoding)] = rule.neutralValue()
            elif rule is None:
                _writeValue(row, encoding, parameters[encoding.name])
            else:
                row[_columnsOf(encoding)] = rule.encodeValue(parameters[encoding.name])
        return row

    def decode(self, x: Tensor) -> dict[str, LevelValue]:
        """Decodes one encoded point into a parameterization Ax accepts.

        The point is first snapped (grid ranges and ordered choices rounded,
        categorical blocks resolved to their largest entry). Fixed values are
        included, derived parameters are computed, and parameters made inactive
        by `dependent_parameters` are left out.

        Args:
            x: A tensor of shape `(d,)`.

        Returns:
            Parameter name to value, in the search space's declaration order.
        """
        snapped = self.snapColumns(x.detach().to(self._dtype))
        chosen: dict[str, LevelValue] = {
            encoding.name: self._readParameter(snapped, encoding)
            for encoding in self._encodings
        }
        chosen.update(self._fixed_values)
        active = self._activeNames(chosen)

        derived_values = self._computeDerived({n: v for n, v in chosen.items() if n in active})
        result: dict[str, LevelValue] = {}
        for parameter in self._search_space.parameters:
            if parameter.name in chosen and parameter.name in active:
                result[parameter.name] = chosen[parameter.name]
            elif parameter.name in derived_values:
                result[parameter.name] = derived_values[parameter.name]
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
            column = encoding.column
            rule = self._rules.get(encoding.name)
            if rule is not None:
                columns = _columnsOf(encoding)
                out[..., columns] = rule.snap(out[..., columns])
            elif encoding.kind == "ordered":
                n_levels = len(encoding.levels)
                rank = torch.round(out[..., column] * (n_levels - 1))
                out[..., column] = rank / (n_levels - 1)
            elif encoding.n_columns == 1:
                is_second_level = out[..., column] >= 0.5  # structural: unit-cube midpoint
                out[..., column] = is_second_level.to(self._dtype)
            else:
                block = out[..., column : column + encoding.n_columns]
                winner = block.argmax(dim=-1, keepdim=True)
                out[..., column : column + encoding.n_columns] = torch.zeros_like(
                    block
                ).scatter_(-1, winner, 1.0)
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
            rule = self._rules.get(encoding.name)
            if rule is not None:
                points[:, _columnsOf(encoding)] = rule.sample(uniform[:, latent])
                continue
            if encoding.kind != "categorical":
                points[:, encoding.column] = uniform[:, latent]
                continue
            n_levels = len(encoding.levels)
            index = (uniform[:, latent] * n_levels).floor().clamp(max=n_levels - 1).long()
            if encoding.n_columns == 1:
                points[:, encoding.column] = index.to(self._dtype)
            else:
                points[:, encoding.column : encoding.column + n_levels] = (
                    torch.nn.functional.one_hot(index, n_levels).to(self._dtype)
                )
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
        options = [self._neighborsOfParameter(x, e) for e in ordinal]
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

        All combinations of the unordered choices are returned when there are at
        most `max_combinations` of them; otherwise a uniform random subset of
        that size.

        Args:
            max_combinations: Cap on the number of assignments.
            seed: Seed of the random subset. The draws stop after
                `categorical_subset_attempts_factor * max_combinations` attempts (see
                `EncoderConfig`), so a subset can be smaller than the cap.

        Returns:
            One `{column: value}` dict per assignment; empty if the space has
            no unordered choice.
        """
        blocks = [e for e in self._encodings if e.kind == "categorical"]
        if not blocks:
            return []
        sizes = [len(block.levels) for block in blocks]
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
            for block, index in zip(blocks, assignment, strict=True):
                if block.n_columns == 1:
                    fixed[block.column] = float(index)
                else:
                    for offset in range(block.n_columns):
                        fixed[block.column + offset] = 1.0 if offset == index else 0.0
            result.append(fixed)
        return result

    def _readParameter(self, snapped: Tensor, encoding: ParameterEncoding) -> LevelValue:
        """Reads one parameter's value out of a snapped encoded point.

        Args:
            snapped: A point already rounded by `snapColumns`.
            encoding: The parameter's encoding.

        Returns:
            The value of the parameter.
        """
        rule = self._rules.get(encoding.name)
        if rule is None:
            return _readValue(snapped, encoding)
        return rule.readValue(snapped[_columnsOf(encoding)])

    def _neighborsOfParameter(self, x: Tensor, encoding: ParameterEncoding) -> Tensor:
        """The ways of rounding one discrete ordinal parameter of a relaxed point.

        Args:
            x: A tensor of shape `(d,)`.
            encoding: The parameter's encoding.

        Returns:
            A tensor of shape `(m, n_columns)` of that parameter's columns.
        """
        rule = self._rules.get(encoding.name)
        if rule is None:
            return x.new_tensor(_floorAndCeil(encoding, x[encoding.column])).unsqueeze(-1)
        return rule.roundingNeighbors(x[_columnsOf(encoding)])

    def _activeNames(self, chosen: Mapping[str, LevelValue]) -> set[str]:
        """Names of the parameters that are active given `chosen` values: those
        that are nobody's dependent, plus those a chosen value of an active
        choice switches on.
        """
        active = {name for name in self._search_space.parameter_names} - self._dependent_names
        changed = True
        while changed:
            changed = False
            for choice in self._choices_with_dependents:
                if choice.name not in active or choice.name not in chosen:
                    continue
                switched_on = (choice.dependent_parameters or {}).get(chosen[choice.name], ())
                for name in switched_on:
                    if name not in active:
                        active.add(name)
                        changed = True
        return active

    def _computeDerived(self, values: Mapping[str, LevelValue]) -> dict[str, LevelValue]:
        """Evaluates the derived parameters from the values of the active ones.

        A derived parameter may use another derived one; a derived parameter that depends on a
        parameter absent from `values` (an inactive conditional one) is left out.

        Args:
            values: Active parameter name to value.

        Returns:
            Derived parameter name to its computed value, cast to the parameter's type.
        """
        environment = {
            name: torch.tensor(float(value), dtype=self._dtype)
            for name, value in values.items()
            if not isinstance(value, str)
        }
        computed: dict[str, LevelValue] = {}
        pending = list(self._derived)
        progressed = True
        while pending and progressed:
            progressed = False
            for entry in list(pending):
                derived, names, function = entry
                if not names <= environment.keys():
                    continue
                number = float(function(environment))
                environment[derived.name] = torch.tensor(number, dtype=self._dtype)
                computed[derived.name] = _castDerived(derived.parameter_type, number)
                pending.remove(entry)
                progressed = True
        return computed


def _castDerived(parameter_type: str, number: float) -> LevelValue:
    """Casts a computed number to a derived parameter's declared type.

    Args:
        parameter_type: `"float"`, `"int"` or `"bool"`.
        number: The computed value.

    Returns:
        The value as a `float`, a rounded `int`, or a `bool` (non-zero is `True`).
    """
    if parameter_type == "int":
        return round(number)
    if parameter_type == "bool":
        return number != 0.0
    return number


def _isNumeric(value: object) -> bool:
    """Whether `value` is an `int` or a `float` (a `bool` does not count)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _columnsOf(encoding: ParameterEncoding) -> slice:
    """The columns that a parameter occupies in an encoded point."""
    return slice(encoding.column, encoding.column + encoding.n_columns)


def _encodeChoice(
    parameter: Choice, column: int, ordering_rule: ChoiceOrderingRule
) -> ParameterEncoding:
    """Describes how a `Choice` is laid out: one rank column if ordered, otherwise a 0/1 column
    (two values) or a one-hot block.

    An unset `is_ordered` is decided by `ordering_rule`.

    Args:
        parameter: The choice to encode.
        column: The index of its first column.
        ordering_rule: The rule that says what an unset `is_ordered` means.

    Returns:
        Its encoding. Numeric ordered values are sorted; others keep the order given.
    """
    values: list[LevelValue] = list(parameter.values)
    numeric = all(_isNumeric(value) for value in values)
    ordered = parameter.is_ordered
    if ordered is None:
        ordered = _unsetMeansOrdered(ordering_rule, numeric, len(values))
    if ordered:
        levels = tuple(sorted(values)) if numeric else tuple(values)
        return ParameterEncoding(
            name=parameter.name, kind="ordered", column=column, n_columns=1, levels=levels
        )
    n_columns = 1 if len(values) == 2 else len(values)
    return ParameterEncoding(
        name=parameter.name,
        kind="categorical",
        column=column,
        n_columns=n_columns,
        levels=tuple(values),
    )


def _unsetMeansOrdered(rule: ChoiceOrderingRule, numeric: bool, n_values: int) -> bool:
    """Applies a named ordering rule to a choice whose `is_ordered` is unset.

    Args:
        rule: The rule, a name of `ChoiceOrderingRule`.
        numeric: Whether every value of the choice is a number (a boolean is not one).
        n_values: The number of values of the choice.

    Returns:
        Whether the choice is encoded as ordered.
    """
    if rule == "never":
        return False
    if rule == "numeric":
        return numeric
    if rule == "numeric_over_two_values":
        return numeric and n_values > 2
    assert_never(rule)


def _floorAndCeil(encoding: ParameterEncoding, unit: Tensor) -> tuple[float, ...]:
    """The two nearest legal unit values of an ordered choice around a relaxed value: rounded
    down and rounded up.

    Args:
        encoding: An ordered choice.
        unit: The relaxed value in `[0, 1]`.

    Returns:
        One or two unit values (one when the relaxed value is already on a level).
    """
    denominator = len(encoding.levels) - 1
    position = float(unit.clamp(0.0, 1.0)) * denominator
    low, high = math.floor(position), math.ceil(position)
    return tuple(sorted({low / denominator, high / denominator}))


def _writeCenter(row: Tensor, encoding: ParameterEncoding) -> None:
    """Writes the "unknown" value of an inactive conditional parameter into `row`.

    A rank or 0/1 column of a choice gets its midpoint, a one-hot block gets equal weights.

    Args:
        row: The encoded row to fill in place.
        encoding: The parameter's encoding.
    """
    if encoding.kind == "categorical" and encoding.n_columns > 1:
        row[encoding.column : encoding.column + encoding.n_columns] = 1.0 / encoding.n_columns
    else:
        row[encoding.column] = 0.5  # structural: unit-cube midpoint


def _writeValue(row: Tensor, encoding: ParameterEncoding, value: LevelValue) -> None:
    """Writes one parameter value into the encoded row.

    Args:
        row: The encoded row to fill in place.
        encoding: The parameter's encoding.
        value: The parameter's value.

    Raises:
        ValueError: if a choice value is not among the parameter's levels.
    """
    try:
        index = encoding.levels.index(value)
    except ValueError:
        raise ValueError(
            f"Value {value!r} is not one of the levels {list(encoding.levels)!r} of "
            f"parameter {encoding.name!r}."
        ) from None
    if encoding.kind == "ordered":
        row[encoding.column] = index / (len(encoding.levels) - 1)
    elif encoding.n_columns == 1:
        row[encoding.column] = float(index)
    else:
        row[encoding.column + index] = 1.0


def _readValue(snapped: Tensor, encoding: ParameterEncoding) -> LevelValue:
    """Reads one choice's value out of a snapped encoded point.

    Args:
        snapped: A point already rounded by `snapColumns`.
        encoding: The choice's encoding.

    Returns:
        The value, one of the choice's levels.
    """
    column = encoding.column
    if encoding.kind == "ordered":
        return encoding.levels[round(float(snapped[column]) * (len(encoding.levels) - 1))]
    if encoding.n_columns == 1:
        is_second_level = float(snapped[column]) >= 0.5  # structural: unit-cube midpoint
        return encoding.levels[int(is_second_level)]
    return encoding.levels[int(snapped[column : column + encoding.n_columns].argmax())]
