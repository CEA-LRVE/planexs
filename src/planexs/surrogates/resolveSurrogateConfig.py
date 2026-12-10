"""Resolves the configuration of a surrogate against the `surrogate` registry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.surrogates.surrogateRegistry import surrogateRegistry


def resolveSurrogateConfig(config: Mapping[str, Any] | ComponentConfig) -> ComponentConfig:
    """Turns the configuration of a surrogate into its validated configuration object
    (specification 5.12).

    A surrogate is chosen by name, so a caller gives its configuration as a mapping with the
    `type` of a registered surrogate, as a configuration file does, or as a configuration
    object that was validated earlier (for example the `surrogate` field of a policy's
    configuration). Either way the result is complete: every default is filled in and every
    nested component (kernel, likelihood, outcome transform, fitter) is resolved, so two
    spellings of the same configuration give equal results, which is what the surrogate
    cache compares.

    A configuration object is written out in full and validated again, so a field that was
    changed on it after it was built is checked, and the object that comes back is a new one:
    the argument is never modified.

    Args:
        config: A mapping whose `type` is the registered name of a surrogate, or a validated
            surrogate configuration.

    Returns:
        The validated configuration, an instance of the schema that the surrogate registered.

    Raises:
        ConfigError: if `config` is not a mapping or a configuration, its `type` names no
            registered surrogate (the message lists the names), or it does not validate against
            the surrogate's schema. The message carries the path of the field at fault.
        RegistryError: if the surrogate is registered with a schema that is not a component
            configuration, a defect of the registration.
    """
    data = toResolvedConfig(config) if isinstance(config, ComponentConfig) else config
    return resolveComponent(surrogateRegistry(), data).config
