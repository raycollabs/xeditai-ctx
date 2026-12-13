from collections.abc import Sequence
from typing import Any, Protocol


class VectorPort(Protocol):
    def upsert(self, collection: str, items: Sequence[tuple], key: str) -> int:
        ...

    def search(
        self,
        collection: str,
        query_vector: Sequence[float],
        k: int,
        allowed_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        ...

    def drop(self, collection: str, key: str) -> None:
        ...


class SessionPort(Protocol):
    def append_turn(
        self,
        conversation_id: str,
        role: str,
        text: str,
        *,
        path: str | None = None,
        goal_id: str | None = None,
        token_count: int | None = None,
    ) -> dict[str, Any]:
        ...

    def get_turns(
        self,
        conversation_id: str,
        *,
        after_turn: int = 0,
        goal_id: str | None = None,
    ) -> list[dict[str, Any]]:
        ...

    def total_tokens(self, conversation_id: str, *, after_turn: int = 0) -> int:
        ...

    def latest_summary(self, conversation_id: str) -> dict[str, Any] | None:
        ...

    def save_summary(
        self,
        conversation_id: str,
        covered_turn: int,
        summary: dict[str, Any],
    ) -> dict[str, Any]:
        ...

    def save_node(
        self,
        conversation_id: str,
        level: int,
        first_turn: int,
        last_turn: int,
        body: dict[str, Any],
        token_count: int = 0,
    ) -> dict[str, Any]:
        ...

    def list_nodes(self, conversation_id: str) -> list[dict[str, Any]]:
        ...

    def search_turns(
        self,
        query: str,
        *,
        conversation_id: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        ...

    def close(self) -> None:
        ...


class EmbedderPort(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class ActionIndexPort(Protocol):
    def record_action(self, conversation_id: str, action: dict[str, Any]) -> dict[str, Any]:
        ...

    def match_action(self, conversation_id: str, user_prompt: str) -> dict[str, Any] | None:
        ...


class OntologyPort(Protocol):
    def upsert_node(self, node: dict[str, Any]) -> dict[str, Any]:
        ...

    def upsert_edge(self, edge: dict[str, Any]) -> dict[str, Any]:
        ...

    def graph_related(self, canonical_name: str, max_hops: int = 2) -> list[dict[str, Any]]:
        ...


class BackgroundRunnerPort(Protocol):
    def enqueue(self, conversation_id: str, job_kind: str, payload: dict[str, Any]) -> str:
        ...

    def drain(self, limit: int = 10) -> int:
        ...
