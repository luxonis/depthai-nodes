"""The bundled Luxonis Measure Anything algorithm.

Import the factory on first use so the measure-anything extra stays optional. The
package manifest records source identity and port adaptations.
"""


def create_components(configuration):
    """Create the bundled components with the supplied internal configuration."""
    from .components import Components
    from .hybrid import create_components as create

    bound = create(configuration)
    return Components(bound.find_candidates, bound.measure)
