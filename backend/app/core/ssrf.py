"""SSRF protection for user-supplied Colab IndexTTS-2.5 worker URLs."""

import ipaddress
import socket
from urllib.parse import urlparse

from fastapi import HTTPException


def _is_disallowed_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_worker_url(url: str) -> str:
    """Ensure worker URL is https://, credential-free, and resolves only to public IPs."""
    raw = url.strip().rstrip("/")
    parsed = urlparse(raw)

    if parsed.scheme.lower() != "https":
        raise HTTPException(status_code=400, detail="Colab worker URL must use https://.")
    if parsed.username or parsed.password:
        raise HTTPException(status_code=400, detail="Colab worker URL must not contain embedded credentials.")
    hostname = parsed.hostname
    if not hostname:
        raise HTTPException(status_code=400, detail="Colab worker URL must include a valid hostname.")
    if hostname.lower() in ("localhost", "localhost.localdomain"):
        raise HTTPException(status_code=400, detail="Localhost URLs are not permitted.")

    # Direct IP literal check
    try:
        if _is_disallowed_ip(hostname):
            raise HTTPException(status_code=400, detail="Private, loopback, or link-local IP addresses are not permitted.")
        return raw
    except ValueError:
        pass

    # DNS resolution check
    port = parsed.port or 443
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise HTTPException(status_code=400, detail=f"Could not resolve worker hostname '{hostname}'.") from exc

    if not infos:
        raise HTTPException(status_code=400, detail=f"No DNS records found for '{hostname}'.")

    for info in infos:
        ip_str = info[4][0]
        if _is_disallowed_ip(ip_str):
            raise HTTPException(
                status_code=400,
                detail="Worker URL resolves to a private, loopback, or link-local IP address.",
            )

    return raw
