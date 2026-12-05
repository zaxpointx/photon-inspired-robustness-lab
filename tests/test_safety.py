import pytest

from prlab.client import ChatClient
from prlab.safety import UnsafeTargetError, check_endpoint


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/v1", "http://localhost:11434/v1", "http://[::1]:8000/v1"])
def test_loopback_allowed(url):
    check_endpoint(url)


@pytest.mark.parametrize("url", ["http://10.0.0.5:8000/v1", "http://192.168.1.20:8000/v1", "http://172.18.0.2:8000/v1"])
def test_private_needs_opt_in(url):
    with pytest.raises(UnsafeTargetError):
        check_endpoint(url)
    check_endpoint(url, allow_private=True)


@pytest.mark.parametrize("url", ["http://8.8.8.8/v1", "https://1.1.1.1/v1", "ftp://127.0.0.1/x", "http:///v1"])
def test_public_and_bad_urls_refused(url):
    with pytest.raises(UnsafeTargetError):
        check_endpoint(url, allow_private=True)


def test_client_refuses_public_target():
    with pytest.raises(UnsafeTargetError):
        ChatClient("http://8.8.8.8/v1", "x", allow_private=True)


@pytest.mark.parametrize("model", ["qwen3.5:cloud", "kimi-k2.6:cloud", "gpt-oss:120b-cloud", "foo-cloud"])
def test_cloud_models_refused_even_on_localhost(model):
    from prlab.client import ChatClient
    from prlab.safety import UnsafeTargetError
    with pytest.raises(UnsafeTargetError):
        ChatClient("http://127.0.0.1:11434/v1", model)


@pytest.mark.parametrize("model", ["qwen3.5:9b-q4_K_M", "gemma4:26b-a4b-it-qat", "llama3.1:8b", "mock-model"])
def test_local_models_allowed(model):
    from prlab.client import ChatClient
    ChatClient("http://127.0.0.1:11434/v1", model)
