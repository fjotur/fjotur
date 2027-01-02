"""How files are fetched from outside: whose check of a site's certificate is used, and that one is."""

import ssl
import urllib.request

import pytest

from fjotur import outside


def test_the_system_checks_certificates_on_windows_and_python_does_elsewhere():
    truststore = pytest.importorskip("truststore")
    assert outside.opener("darwin", {}) is urllib.request.urlopen and outside.opener("linux", {}) is urllib.request.urlopen
    opened = outside.opener("win32", {})
    context = opened.keywords["context"]
    assert opened.func is urllib.request.urlopen and isinstance(context, truststore.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname is True
    for own in ("SSL_CERT_FILE", "SSL_CERT_DIR"):  # certificates of the owner's own go on being read
        assert outside.opener("win32", {own: "somewhere"}) is urllib.request.urlopen


def test_a_model_and_an_upgrade_are_fetched_so():
    import inspect

    from fjotur.host import __main__ as host
    from fjotur import app

    assert "opener=outside.opener()" in inspect.getsource(host) and "opener=outside.opener()" in inspect.getsource(app)
