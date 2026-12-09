"""The `config` layer: study-level configuration (specification 5.1, 5.12).

A component is configured by its own schema, which lives with the component. What no component
owns is the configuration of a whole study: its problem, its goal, its policy, its seed and the
settings that every component shares. That is `StudyConfig`, and this layer exists to hold it.
The functions that read and write configuration files (JSON and YAML, as plain
dictionaries) are generic and live in `planexs.core.configFiles`. `StudyConfig` is read from
such a dictionary with `validateConfig`, and `Study.fromConfig` builds the study that it
describes.

The rule of this layer: it may import `planexs.core`, `planexs.domain` and every layer that
defines a kind of component, since a study configuration holds a goal and a policy, and no
higher layer. The `study` layer imports it.

This layer defines no kind of component, so there is nothing to register here.
"""

from planexs.config import StudyConfig

__all__ = ["StudyConfig"]
