"""Stateless, pinned Ollama Base generation and optional JSON chat completions."""

from time import perf_counter
from urllib.parse import urlsplit

import httpx

from .audit import read_json, write_json
from .settings import canonical_json, fingerprint

TEMPERATURE = 0
CONTEXT_TOKENS = 8192
RESPONSE_TOKENS = 520
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class ModelError(Exception):
    pass


class ModelSession:
    """Owns provider readiness for a single review or experiment, and reuses a disk cache."""

    def __init__(self, settings, backend, seed, cache_only=False, transport=None):
        self.settings = settings
        self.backend = backend
        self.seed = seed
        self.cache_only = cache_only
        self.transport = transport
        self.model = {"rules": "historical-policy-v1", "ollama": settings.ollama_model, "api": settings.api_model}[backend]
        self.digest = settings.ollama_digest.removeprefix("sha256:").lower() if backend == "ollama" else None
        self.endpoint = settings.ollama_url if backend == "ollama" else settings.api_base if backend == "api" else ""
        self.runtime = None
        self.ready = False
        self.failure = None

    @property
    def model_id(self):
        return f"{self.backend}:{self.model}" + (f"@{self.digest}" if self.digest else "")

    def metadata(self):
        return {
            "backend": self.backend, "model_id": self.model_id, "model": self.model, "digest": self.digest,
            "temperature": TEMPERATURE if self.backend != "rules" else None, "seed": self.seed,
            "context_tokens": CONTEXT_TOKENS if self.backend == "ollama" else None,
            "max_output_tokens": RESPONSE_TOKENS if self.backend != "rules" else None,
            "timeout_seconds": self.settings.llm_timeout if self.backend != "rules" else None,
            "cache_only": self.cache_only, "runtime_version": self.runtime,
            "protocol": {"ollama": "raw JSON generation", "api": "JSON chat completion"}.get(self.backend),
        }

    def _check_provider(self, client):
        endpoint = urlsplit(self.endpoint)
        if self.backend == "api":
            if not self.settings.api_configured:
                raise ModelError("API backend is unconfigured.")
            if endpoint.username or endpoint.password or not (
                endpoint.hostname and (endpoint.scheme == "https" or endpoint.hostname in LOOPBACK and endpoint.scheme == "http")
            ):
                raise ModelError("The API base must use HTTPS or loopback HTTP.")
            return
        if endpoint.scheme not in {"http", "https"} or endpoint.hostname not in LOOPBACK or endpoint.username or endpoint.password:
            raise ModelError("The Ollama endpoint must be a direct loopback URL.")
        try:
            inventory = client.get(f"{self.endpoint}/api/tags", timeout=2).raise_for_status().json()
            selected = next((item for item in inventory["models"] if item.get("name") == self.model), None)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ModelError("Local Ollama is unavailable.") from exc
        if selected is None:
            raise ModelError("The pinned Base model is absent from this Ollama runtime.")
        if selected.get("digest", "").removeprefix("sha256:").lower() != self.digest:
            raise ModelError("The installed Ollama model digest differs from the pinned Base checkpoint.")
        if selected.get("remote_host") or selected.get("remote_model"):
            raise ModelError("The installed model uses a remote runtime.")
        try:
            self.runtime = client.get(f"{self.endpoint}/api/version", timeout=2).raise_for_status().json().get("version")
        except (httpx.HTTPError, ValueError, AttributeError):
            self.runtime = None

    def _generate(self, client, system, evidence, schema):
        serialized = canonical_json(evidence)
        if self.backend == "ollama":
            citations = canonical_json(evidence["required_evidence_ids"])
            prompt = f"{system}\n\nEvidence (JSON):\n{serialized}\n\nRequired citations: {citations}\nDecision (one JSON object):\n"
            payload = {
                "model": self.model, "prompt": prompt, "stream": False, "raw": True, "format": schema,
                "options": {"temperature": TEMPERATURE, "seed": self.seed, "num_ctx": CONTEXT_TOKENS, "num_predict": RESPONSE_TOKENS},
            }
            body = client.post(f"{self.endpoint}/api/generate", json=payload).raise_for_status().json()
            if body.get("remote_host") or body.get("remote_model") or body.get("model") != self.model:
                raise ModelError("Ollama did not report the pinned local model tag.")
            if body.get("done") is not True or body.get("done_reason") == "length":
                raise ModelError("Ollama did not complete the structured response.")
            return body["response"], body["model"], body.get("eval_count")
        payload = {
            "model": self.model, "temperature": TEMPERATURE, "seed": self.seed,
            "max_completion_tokens": RESPONSE_TOKENS, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": serialized}],
        }
        response = client.post(f"{self.endpoint}/chat/completions", json=payload,
                               headers={"Authorization": f"Bearer {self.settings.api_key}"})
        body = response.raise_for_status().json()
        choice = body["choices"][0]
        if choice.get("finish_reason") not in (None, "stop"):
            raise ModelError("The provider did not complete the structured response.")
        return choice["message"]["content"], body.get("model"), body.get("usage", {}).get("completion_tokens")

    def complete(self, system, evidence, schema):
        key = fingerprint({
            "model_id": self.model_id, "protocol": self.metadata()["protocol"], "seed": self.seed,
            "endpoint": self.endpoint if self.backend == "api" else None, "temperature": TEMPERATURE,
            "context_tokens": CONTEXT_TOKENS, "max_output_tokens": RESPONSE_TOKENS,
            "system": system, "evidence": evidence, "schema": schema,
        })
        path = self.settings.home / "models" / "llm" / f"{key}.json"
        if path.exists():
            cached = read_json(path)
            return {**cached, "cached": True, "cache_key": key, "latency_ms": None}
        if self.cache_only:
            raise ModelError("No matching cached LLM response.")
        if self.backend == "rules":
            raise ModelError("No LLM backend was selected for this strategy.")
        if self.failure:
            raise ModelError(self.failure)
        timeout = httpx.Timeout(self.settings.llm_timeout, connect=min(3.0, self.settings.llm_timeout))
        with httpx.Client(timeout=timeout, transport=self.transport, trust_env=False) as client:
            if not self.ready:
                try:
                    self._check_provider(client)
                except ModelError as exc:
                    self.failure = str(exc)
                    raise
                self.ready = True
            start = perf_counter()
            try:
                content, observed_model, count = self._generate(client, system, evidence, schema)
            except httpx.HTTPStatusError as exc:
                raise ModelError(f"The model endpoint returned HTTP {exc.response.status_code}.") from exc
            except httpx.TimeoutException as exc:
                raise ModelError("Model inference timed out.") from exc
            except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                raise ModelError("The model endpoint returned an unavailable or unreadable response.") from exc
        latency = (perf_counter() - start) * 1000
        if not isinstance(content, str) or len(content) > 24_000:
            raise ModelError("The model response was empty or exceeded its structured-output limit.")
        stored = {
            "content": content, "origin_latency_ms": latency, "observed_model": observed_model,
            "output_tokens": count, "runtime_version": self.runtime,
        }
        write_json(path, stored)
        return {**stored, "cached": False, "cache_key": key, "latency_ms": latency}
