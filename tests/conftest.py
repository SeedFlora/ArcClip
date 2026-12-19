"""Default tests use no network, model downloads, GPU or cloud accounts."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-browser", action="store_true", help="Run local Chromium UI smoke tests without model inference"
    )
    parser.addoption(
        "--run-media", action="store_true", help="Run real FFmpeg against labeled synthetic media"
    )
    parser.addoption(
        "--run-integration",
        action="store_true",
        help="Run real ASR/Ollama against explicitly permitted local media",
    )


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "browser" in item.keywords and not config.getoption("--run-browser"):
            item.add_marker(pytest.mark.skip(reason="Local Chromium test is opt-in: --run-browser"))
        if "media" in item.keywords and not config.getoption("--run-media"):
            item.add_marker(pytest.mark.skip(reason="Real FFmpeg test is opt-in: --run-media"))
        if "integration" in item.keywords and not config.getoption("--run-integration"):
            item.add_marker(
                pytest.mark.skip(reason="Real models/permitted video required: --run-integration")
            )
