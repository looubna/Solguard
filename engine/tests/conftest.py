"""Engine tests run as a signed-in test user with every right on every site (a test-only role), so each test reaches
every route; the access rules themselves are tested in test_auth.py (which signs in for real)."""
import pytest

from heatsim import analysis_api, auth, jobs
from heatsim.api import app

TEST_USER = {'id': 'test', 'email': 'test@solguard.local', 'name': 'Test', 'sites': {'*': 'test'}}


@pytest.fixture(autouse=True)
def signed_in(request, tmp_path, monkeypatch):
    monkeypatch.setattr(auth, 'DIR', tmp_path / 'auth')
    monkeypatch.setattr(jobs, 'DIR', tmp_path / 'jobs')  # never the real job queue
    monkeypatch.setattr(analysis_api, 'RESERVE_BYTES', 0)  # this computer's free disk is not under test (test_upload_space is)
    if request.node.get_closest_marker('real_auth'):
        yield
        return
    monkeypatch.setitem(auth.CAPS, 'test', set().union(*auth.CAPS.values()))
    app.dependency_overrides[auth.current_user] = lambda: TEST_USER
    yield
    app.dependency_overrides.pop(auth.current_user, None)


def pytest_configure(config):
    config.addinivalue_line('markers', 'real_auth: sign in for real instead of the test admin')
