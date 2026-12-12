"""Keep small numerical tests predictable on CPUs with many cores."""

import pytest
import torch


@pytest.fixture(autouse=True, scope="session")
def cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture(autouse=True)
def random_state():
    precision = torch.get_float32_matmul_precision()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        yield
    torch.set_float32_matmul_precision(precision)
