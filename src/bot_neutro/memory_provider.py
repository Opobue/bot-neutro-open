"""Contrato de interfaz para el proveedor de memoria de usuario.

El core no sabe cómo se almacena la memoria ni qué hay en ella.
Solo sabe que puede cargar y actualizar un perfil de usuario.
"""
from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable


class UserMemory:
    """Perfil de memoria de un usuario.

    Attributes:
        user_id: Identificador único del usuario (cliente_id o tienda_id).
        context_summary: Resumen rodante en lenguaje natural (≤ 300 palabras).
        facts: Hechos verificados extraídos de conversaciones.
        observations: Patrones inferidos por el agente.
    """

    def __init__(
        self,
        user_id: str,
        context_summary: str = "",
        facts: Optional[dict[str, Any]] = None,
        observations: str = "",
    ) -> None:
        self.user_id = user_id
        self.context_summary = context_summary
        self.facts: dict[str, Any] = facts or {}
        self.observations = observations

    def to_context_string(self) -> str:
        """Formatea la memoria como string para inyectar en el prompt del LLM."""
        parts: list[str] = []
        if self.context_summary:
            parts.append(f"Historial reciente: {self.context_summary}")
        if self.facts:
            facts_str = "; ".join(f"{k}: {v}" for k, v in self.facts.items())
            parts.append(f"Datos conocidos: {facts_str}")
        if self.observations:
            parts.append(f"Observaciones: {self.observations}")
        return "\n".join(parts)


@runtime_checkable
class MemoryProvider(Protocol):
    """Interfaz que deben implementar todos los proveedores de memoria."""

    def load(self, user_id: str) -> Optional[UserMemory]:
        """Carga el perfil de memoria del usuario. Retorna None si no existe."""
        ...

    def update(self, user_id: str, interaction: dict[str, Any]) -> None:
        """Actualiza la memoria con los datos de la interacción actual.

        Args:
            user_id: ID del usuario.
            interaction: Dict con al menos 'intent', 'user_message', 'bot_response'.
        """
        ...
