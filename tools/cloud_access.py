"""Streamlit credentials and the per-session web access gate."""

import hmac
import os
from hashlib import sha256

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from .cloud_budget import DEFAULT_MAX_CALLS, DEFAULT_TOKEN_BUDGET, service_budget


SECRET_KEYS = (
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL",
    "APP_ACCESS_PASSWORD", "API_MAX_CALLS", "API_TOKEN_BUDGET",
)


def cloud_settings() -> dict:
    try:
        values = {key: st.secrets[key] for key in SECRET_KEYS if key in st.secrets}
    except StreamlitSecretNotFoundError:
        values = {}
    values.update({key: os.environ[key] for key in SECRET_KEYS if key in os.environ})
    return values


def configured_budget(values):
    def limit(key, default):
        value = values.get(key, default)
        if type(value) is int and value > 0:
            return value
        if isinstance(value, str) and value.isascii() and value.isdecimal() and int(value) > 0:
            return int(value)
        raise ValueError(f"{key} 必须是正整数。")

    return service_budget(limit("API_MAX_CALLS", DEFAULT_MAX_CALLS),
                          limit("API_TOKEN_BUDGET", DEFAULT_TOKEN_BUDGET))


def require_access(password) -> None:
    if not isinstance(password, str) or not password.strip():
        st.error("访问密码尚未配置。请在服务端设置 APP_ACCESS_PASSWORD。")
        st.stop()
    expected = password.encode("utf-8")
    fingerprint = sha256(expected).hexdigest()
    if hmac.compare_digest(st.session_state.get("cloud_auth", ""), fingerprint):
        if st.sidebar.button("退出访问", key="cloud_logout"):
            st.session_state.clear()
            st.rerun()
        return

    st.session_state.pop("cloud_auth", None)
    for key in ("history", "rag_history", "tool_history", "api_connection"):
        st.session_state.pop(key, None)

    def authenticate():
        candidate = st.session_state.pop("cloud_password", "").encode("utf-8")
        if hmac.compare_digest(candidate, expected):
            st.session_state["cloud_auth"] = fingerprint
            st.session_state.pop("cloud_login_failed", None)
        else:
            st.session_state["cloud_login_failed"] = True

    st.title("MedVision Agent")
    with st.form("cloud_login"):
        st.text_input("访问密码", type="password", key="cloud_password")
        st.form_submit_button("验证并进入", on_click=authenticate)
    if st.session_state.get("cloud_login_failed"):
        st.error("访问密码不正确。")
    st.stop()
