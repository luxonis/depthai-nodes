"""Measure Anything computation, mechanically ported from Luxonis.

The factory is imported only when used so the measure-anything extra remains optional.
The package manifest records source identity and port adaptations.
"""


def create_components(configuration):
    """Bind the bundled factory to an internal configuration."""
    from .components import Components
    from .hybrid import create_components as create

    bound = create(configuration)
    return Components(bound.find_candidates, bound.measure)
