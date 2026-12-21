"""A plugin of planexs: a kernel, an acquisition and an analysis that live outside the package.

This is the package of use case UC-11 (roadmap task P9-11). It is what a laboratory might
publish for its own work: it imports only the contracts of planexs (the abstract class and the
registration decorator of each kind, the configuration base and the types that a contract
hands over), registers its components under names of its own, and declares an entry point in
the group `planexs.plugins`, so that `planexs.core.loadPlugins.loadPlugins` imports it.

What it adds:

- the kernel `lab_rational_quadratic_v1` (`RationalQuadraticKernelBuilder`, with its settings
  in `RationalQuadraticKernelConfig`): a rational quadratic covariance function;
- the acquisition `lab_quantile_bound_v1` (`QuantileBoundBuilder`, with its settings in
  `QuantileBoundConfig`, which builds the native `QuantileBoundFunction`): a quantile of the
  predicted objective, for one point at a time;
- the analysis `lab_fit_report_v1` (`FitReport`, with its settings in `FitReportConfig`): the
  best value after each trial and the kernel of the fitted model, as a `FitReportResult`.

A module that registers a component must be imported here, one line per module, or the
component is silently unregistered.
"""

from uc11_lab_plugin import (
    FitReport,
    QuantileBoundBuilder,
    RationalQuadraticKernelBuilder,
)

__all__ = ["FitReport", "QuantileBoundBuilder", "RationalQuadraticKernelBuilder"]
