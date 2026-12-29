"""Fixed-host JSON HTTPS transport, with no redirects, proxies or automatic retries."""
import json
import socket
import urllib.error
import urllib.request

from src.handlers.error_handler import ProviderError


class _RejectRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HTTPSJSONTransport:
    ENDPOINTS = frozenset((
        "https://api.openai.com/v1/chat/completions",
        "https://api.anthropic.com/v1/messages",
    ))

    def __init__(self):
        # Explicit endpoints only; don't let an environment-defined proxy or
        # redirect receive the Authorization or x-api-key headers.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _RejectRedirect())

    def post(self, endpoint, headers, body, *, timeout, max_response_bytes):
        if endpoint not in self.ENDPOINTS:
            raise ProviderError("Unsupported provider endpoint.")
        try:
            req = urllib.request.Request(endpoint, headers=headers,
                data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"), method="POST")
            with self._opener.open(req, timeout=timeout) as response:
                if response.status != 200:
                    raise ProviderError("Provider rejected the request.", response.status)
                raw = response.read(max_response_bytes + 1)
            if len(raw) > max_response_bytes:
                raise ProviderError("Provider response exceeded the configured size limit.")
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ProviderError("Unexpected provider response format.")
            return result
        except urllib.error.HTTPError as exc:
            status = exc.code
            exc.close()
            raise ProviderError("Provider rejected the request.", status) from None
        except (socket.timeout, TimeoutError):
            raise ProviderError("Provider request timed out; not retried.") from None
        except urllib.error.URLError:
            raise ProviderError("Provider connection failed; not retried.") from None
        except (OSError, ValueError, UnicodeError, TypeError):
            raise ProviderError("Provider returned an invalid response or connection failed.") from None
