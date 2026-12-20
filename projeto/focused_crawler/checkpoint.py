"""
Checkpoint / resume / graceful shutdown para a coleta prolongada (dias).

Persiste o estado do crawl (fila, visitados, proveniência, contadores) em JSON,
permitindo retomar após interrupção, e instala um handler de sinais para
encerramento gracioso (salva o estado antes de sair).

Usado APENAS pela coleta massiva — o experimento controlado não instala handler
nem grava checkpoint, permanecendo inalterado.
"""

from __future__ import annotations

import json
import signal
from pathlib import Path
from typing import Any, Dict


# ── Persistência do estado ────────────────────────────────────────────────────

def save_checkpoint(path: str | Path, state: Dict[str, Any]) -> None:
    """Grava o estado de forma atômica (arquivo temporário + rename)."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_checkpoint(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checkpoint_exists(path: str | Path) -> bool:
    return Path(path).exists()


# ── Encerramento gracioso (SIGINT/SIGTERM) ────────────────────────────────────

_STATE = {"shutdown": False}


def request_shutdown(*_args) -> None:
    _STATE["shutdown"] = True


def install_shutdown_handler() -> None:
    """Instala handler de SIGINT/SIGTERM (só no processo principal da coleta)."""
    try:
        signal.signal(signal.SIGINT, request_shutdown)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        signal.signal(signal.SIGTERM, request_shutdown)
    except (ValueError, OSError, AttributeError):
        pass


def shutdown_requested() -> bool:
    return _STATE["shutdown"]


def reset_shutdown() -> None:
    _STATE["shutdown"] = False
