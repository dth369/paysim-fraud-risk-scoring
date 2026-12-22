import pandas as pd
import pytest

from fraud.synthetic import make_paysim  # noqa: F401  (re-exported for tests)


@pytest.fixture
def paysim() -> pd.DataFrame:
    return make_paysim()
