"""Explicit adapters for institution-hosted inference and tokenization."""

from __future__ import annotations

import json
import os
from time import perf_counter

import httpx
import numpy as np


class Endpoint:
    def __init__(self, variable, timeout, key):
        self.url = os.environ.get(variable, "").rstrip("/")
        self.variable = variable
        token = os.environ.get(key)
        self.client = httpx.Client(
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            headers={"Authorization": "Bearer " + token} if token else {},
        )

    def post(self, route, payload):
        if not self.url:
            raise RuntimeError(f"Set {self.variable} for {route} on the course network")
        response = self.client.post(self.url + route, json=payload)
        response.raise_for_status()
        return response.json()

    def close(self):
        self.client.close()


class Gateway:
    """The completion endpoint must accept token IDs without retokenization."""

    def __init__(self, config):
        self.cfg = config
        timeout = config.get("timeout", 120)
        self.lm = Endpoint("MPKG_LM_URL", timeout, "MPKG_LM_KEY")
        self.encoder = Endpoint("MPKG_ENCODER_URL", timeout, "MPKG_ENCODER_KEY")
        self._tokenizer = None

    def close(self):
        self.encoder.close()
        self.lm.close()

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            path = os.getenv("MPKG_TOKENIZER")
            if not path:
                raise RuntimeError("Set MPKG_TOKENIZER to the model's tokenizer.json")
            self._tokenizer = Tokenizer.from_file(path)
            self._tokenizer.no_padding()
            self._tokenizer.no_truncation()
        return self._tokenizer

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def __call__(self, text):
        return self.encode([text])[0]

    def encode(self, texts, modality="text"):
        batch_size = self.cfg.get("batch_size", 32)
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            model = self.cfg.get("encoders", {}).get(modality, modality)
            data = self.encoder.post("/embeddings", {"input": batch, "model": model})["data"]
            data.sort(key=lambda r: r["index"])
            if [r["index"] for r in data] != list(range(len(batch))):
                raise ValueError("Missing, duplicate or misplaced embedding")
            vectors.extend(r["embedding"] for r in data)
        return np.asarray(vectors, dtype=np.float32)

    def contextual(self, text):
        return np.asarray(
            self.encoder.post("/contextual", {"input": text})["states"], dtype=np.float32
        )

    def complete(self, prompt, seed, *, repair=False):
        limit = self.cfg.get("max_tokens", 512)
        if not 0 < limit <= 512:
            raise ValueError("Output budget must be in [1,512]")
        if len(prompt) + limit > self.cfg["context"]:
            raise ValueError(
                f"Prompt has {len(prompt)} tokens. Increase context or reduce excerpt length."
            )
        model = self.cfg["model"]
        if repair:
            model = self.cfg.get("repair_model", model)
        payload = {
            "model": model,
            "prompt": prompt,
            "seed": int(seed),
            "max_tokens": limit,
            "temperature": self.cfg.get("temperature", 0.0),
            "top_p": self.cfg.get("top_p", 1.0),
        }
        if self.cfg.get("json_mode", False):
            payload["response_format"] = {"type": "json_object"}
        reply = self.lm.post("/completions", payload)
        if reply["choices"][0].get("finish_reason") == "length":
            raise ValueError("Truncated completion. Check model format and the output budget.")
        if reply.get("usage", {}).get("prompt_tokens", len(prompt)) != len(prompt):
            raise ValueError(
                "Server changed prompt length. Disable automatic BOS and chat rendering."
            )
        return reply["choices"][0]["text"]


def parse_object(s):
    raw = s.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[-1][:-3].strip()
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object from the model")
    return obj


class Session:
    """One request with actual input token counts for all stages."""

    def __init__(self, api, seed):
        self.api, self.seed = api, seed
        self.trace = []

    def prompt(self, text, slot=None, hidden=False):
        api = self.api
        ids = api.tokens(api.cfg.get("prefix", "") + text)
        if slot is not None:
            ids += api.tokens("\nConnector paths:\n")
            path_ids = api.tokens(slot)
            if hidden:
                neutral = api.cfg.get("neutral_token_id")
                if neutral is None:
                    fill = api.tokens(" ")
                    if len(fill) != 1:
                        raise ValueError("Set model.neutral_token_id to a non-special single token")
                    neutral = fill[0]
                path_ids = [neutral] * len(path_ids)
            ids += path_ids
        return ids + api.tokens(api.cfg.get("suffix", "\nResponse:\n"))

    def call(self, stage, text, slot=None, hidden=False):
        ids = self.prompt(text, slot, hidden)
        start = perf_counter()
        reply = self.api.complete(ids, self.seed, repair=stage == "repair")
        self.trace.append({"stage": stage, "tokens": len(ids), "seconds": perf_counter() - start})
        try:
            return parse_object(reply)
        except ValueError as exc:
            raise ValueError(f"{stage} did not return a valid JSON object") from exc

    def cost(self, retrieval, elapsed):
        return {
            **retrieval.get("costs", {}),
            "latency_s": elapsed,
            "calls": len(self.trace),
            "tokens": sum(row["tokens"] for row in self.trace),
            "stages": self.trace,
        }
