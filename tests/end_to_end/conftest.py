import pytest


@pytest.fixture(autouse=True)
def log_e2e_progress(request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("e2e") is None:
        return
    cases = [
        item
        for item in request.session.items
        if item.get_closest_marker("e2e") is not None
    ]
    index = cases.index(request.node) + 1
    print(f"\nStarting E2E case {index}/{len(cases)}", flush=True)
