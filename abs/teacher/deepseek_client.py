# abs/teacher/deepseek_client.py
# English comments required for code.

from __future__ import annotations

import os
import json
import time
import hashlib
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional

from openai import OpenAI


@dataclass
class DeepSeekConfig:
    base_url: str
    api_key: str
    model: str = "deepseek-chat"
    # Conservative defaults for stability
    qps: float = 0.8          # requests per second (serial)
    max_retries: int = 6
    timeout_s: int = 60
    temperature: float = 0.0
    max_tokens: int = 1024


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def make_cache_key(*, model: str, temperature: float, system_prompt: str, user_prompt: str, task_id: str) -> str:
    payload = json.dumps(
        {
            "model": model,
            "temperature": temperature,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "task_id": task_id,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return _sha256(payload)


def _sleep_for_qps(qps: float) -> None:
    if qps <= 0:
        return
    time.sleep(1.0 / qps)


def _is_retryable_status(code: int) -> bool:
    return code == 429 or (500 <= code <= 599)


def _backoff_sleep(attempt: int) -> None:
    # Exponential backoff with jitter, capped
    base = min(60.0, (2 ** attempt))
    jitter = random.uniform(0, 0.3 * base)
    time.sleep(base + jitter)


def _append_jsonl(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _load_jsonl_to_dict(path: str, key_field: str) -> Dict[str, Dict[str, Any]]:
    data: Dict[str, Dict[str, Any]] = {}
    if not os.path.exists(path):
        return data
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                k = obj.get(key_field)
                if k:
                    data[k] = obj
            except Exception:
                # Skip malformed lines
                continue
    return data


class DeepSeekTeacher:
    def __init__(self, cfg: DeepSeekConfig, *, log_path: str):
        self.cfg = cfg
        self.log_path = log_path
        self.client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)

    def call_chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        request_id: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        temp = self.cfg.temperature if temperature is None else temperature
        mtok = self.cfg.max_tokens if max_tokens is None else max_tokens

        # Rate limit (serial)
        _sleep_for_qps(self.cfg.qps)

        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temp,
                    max_tokens=mtok,
                    timeout=self.cfg.timeout_s,
                )
                content = resp.choices[0].message.content if resp.choices else ""
                out = {
                    "request_id": request_id,
                    "model": self.cfg.model,
                    "temperature": temp,
                    "max_tokens": mtok,
                    "content": content,
                }
                _append_jsonl(self.log_path, {"type": "ok", **out})
                return out

            except Exception as e:
                # Try to infer HTTP status code from OpenAI SDK error if present
                status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
                _append_jsonl(self.log_path, {"type": "err", "request_id": request_id, "status": status, "error": repr(e), "attempt": attempt})

                if isinstance(status, int) and not _is_retryable_status(status):
                    raise

                if attempt >= self.cfg.max_retries:
                    raise

                _backoff_sleep(attempt)

        raise RuntimeError("Unreachable: retries exhausted")


def load_teacher_from_env(*, qps: float = 0.8) -> DeepSeekTeacher:
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "").strip()
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip()
    if not base_url or not api_key:
        raise RuntimeError("Missing DEEPSEEK_BASE_URL or DEEPSEEK_API_KEY in environment.")

    cfg = DeepSeekConfig(base_url=base_url, api_key=api_key, model=model, qps=qps)
    return DeepSeekTeacher(cfg, log_path=os.path.join(os.environ.get("ABS_LOG_DIR", "logs"), "teacher_api.jsonl"))


def resume_cached_responses(cache_jsonl: str) -> Dict[str, Dict[str, Any]]:
    # cache_jsonl contains lines with {"cache_key": "...", ...}
    return _load_jsonl_to_dict(cache_jsonl, key_field="cache_key")
