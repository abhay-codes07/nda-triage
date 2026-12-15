"""All settings in one place. Values come from the environment (.env)."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


@dataclass(frozen=True)
class Config:
    data_dir: Path = ROOT / "data" / "contract-nli"
    cache_dir: Path = ROOT / "cache"
    results_dir: Path = ROOT / "results"

    # LLM (same model for every system)
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    llm_min_interval: float = float(os.getenv("LLM_MIN_INTERVAL", "4.5"))  # seconds between calls
    # list price per 1M tokens, only used to report a paid-tier cost equivalent
    price_in: float = float(os.getenv("PRICE_IN_PER_M", "0.10"))
    price_out: float = float(os.getenv("PRICE_OUT_PER_M", "0.40"))

    # Retrieval (shared by vector and graph so the comparison is fair)
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    candidates: int = 20  # vector top-k before rerank
    budget_tokens: int = int(os.getenv("BUDGET_TOKENS", "700"))  # evidence budget per checklist item
    graph_seeds: int = int(os.getenv("GRAPH_SEEDS", "8"))  # top spans whose neighbours we follow
    graph_neighbors: int = int(os.getenv("GRAPH_NEIGHBORS", "2"))  # neighbours kept per seed

    # HydraDB
    hydradb_uri: str = os.getenv("HYDRADB_URI", "bolt://127.0.0.1:7687")
    hydradb_token: str = os.getenv("HYDRADB_TOKEN", "local-development-token-32-bytes")
    namespace: str = os.getenv("GRAPH_NAMESPACE", "nda")


CONFIG = Config()
