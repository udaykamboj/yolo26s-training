"""Verified HTTPS using native Windows certificate-chain validation."""
import importlib
import os
import ssl
import sys
import urllib.request
from functools import lru_cache
from pathlib import Path


def _truststore():
    try:
        return importlib.import_module('pip._vendor.truststore')
    except ImportError:
        # The private PSF Python includes ensurepip even before pip is installed.
        # Its pinned, verified bundled wheel already contains truststore. No
        # network download or extra environment installation is needed here.
        import ensurepip
        wheels = sorted((Path(ensurepip.__file__).parent / '_bundled').glob('pip-*.whl'))
        if not wheels:
            raise RuntimeError('The private Python runtime is missing its bundled HTTPS certificate support')
        wheel = str(wheels[-1])
        sys.path.insert(0, wheel)
        try:
            return importlib.import_module('pip._vendor.truststore')
        finally:
            sys.path.remove(wheel)


def configure_https():
    """Application entry-point setup, before importing third-party downloaders."""
    if os.name == 'nt':
        _truststore().inject_into_ssl()


@lru_cache(maxsize=1)
def tls_context():
    if os.name == 'nt':
        # CryptoAPI honors Windows roots and fetches missing intermediate CAs,
        # just as pip's own Windows trust support does. Verification stays on.
        context = _truststore().SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    else:
        context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    return context


def urlopen(request, timeout=45):
    return urllib.request.urlopen(request, timeout=timeout, context=tls_context())


def network_error(exc):
    message = str(exc)
    if 'CERTIFICATE_VERIFY_FAILED' in message or 'certificate verify failed' in message.lower():
        return (f'{message}. Certificate verification remains enabled. Check Windows date/time, '
                'Windows root-certificate updates, and any antivirus/proxy HTTPS inspection policy.')
    return message
