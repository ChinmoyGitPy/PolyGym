import pytest

from polygym.engine.api import cpp_available


@pytest.fixture(params=["python", "cpp"])
def backend(request):
    """Run a test once per engine backend (the C++ one is skipped when polygym._core is not built)."""
    if request.param == "cpp" and not cpp_available():
        pytest.skip("C++ engine (polygym._core) not built")
    return request.param
