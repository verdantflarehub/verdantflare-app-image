"""Select the credential only for list and quote on /v1/budget."""
import os

from .channel import ChannelRejected


def budget_token(source, execution_token):
    prefix = {"google": "GOOGLE", "grok": "GROK", "google-flow": "GOOGLE_FLOW"}[source]
    key = prefix + "_IMAGE_BUDGET_TOKEN"
    mode = os.getenv(prefix + "_BUDGET_MODE", "shared")
    # A partially mounted binding must never select the execution credential.
    if mode == "shared" and key not in os.environ:
        return execution_token
    token = os.getenv(key, "")
    if (mode != "dedicated" or len(token) < 32 or not token.isascii()
            or not token.isprintable() or " " in token or token == execution_token):
        raise ChannelRejected("authorization_required")
    return token
