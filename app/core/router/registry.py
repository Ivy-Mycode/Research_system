import os
from dataclasses import dataclass, field

from app.core.memory import BaseMemoryStore, LayeredMemoryStore, SqlMemoryStore, ThreadHistoryMemoryStore
from app.core.retrievers import BaseRetriever, HybridRetriever, LegacyRetriever
from app.core.retrievers.knowledge import KnowledgeRetriever
from app.core.skills import BaseSkill, PassthroughSkill


@dataclass
class ComponentRegistry:
    """Holds default runtime components behind stable interfaces."""

    retriever: BaseRetriever
    memory_store: BaseMemoryStore
    skills: dict[str, BaseSkill] = field(default_factory=dict)

    def register_skill(self, skill: BaseSkill) -> None:
        self.skills[skill.name] = skill

    def get_skill(self, name: str) -> BaseSkill | None:
        return self.skills.get(name)


def build_default_component_registry() -> ComponentRegistry:
    """Create the default runtime registry used by the current application."""

    retriever_mode = os.getenv("RETRIEVER_MODE", "hybrid").strip().lower()
    if retriever_mode == "legacy":
        retriever: BaseRetriever = LegacyRetriever()
    elif retriever_mode == "plain_hybrid":
        retriever = HybridRetriever(
            top_k=int(os.getenv("RETRIEVER_TOP_K", "8")),
            dense_weight=float(os.getenv("RETRIEVER_DENSE_WEIGHT", "0.45")),
            sparse_weight=float(os.getenv("RETRIEVER_SPARSE_WEIGHT", "0.55")),
        )
    else:
        retriever = KnowledgeRetriever(
            top_k=int(os.getenv("RETRIEVER_TOP_K", "8")),
        )

    registry = ComponentRegistry(
        retriever=retriever,
        memory_store=LayeredMemoryStore(
            history_store=ThreadHistoryMemoryStore(),
            structured_store=SqlMemoryStore(),
        ),
    )
    registry.register_skill(PassthroughSkill())
    return registry
