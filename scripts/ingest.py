"""Build the HydraDB graph for one split: python scripts/ingest.py --split test"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nda.config import CONFIG
from nda.data import load_split
from nda.graph_store import ingest_contract, open_graph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    args = parser.parse_args()

    split = load_split(args.split, CONFIG.data_dir)
    done_file = CONFIG.cache_dir / f"ingested_{args.split}.txt"
    done_file.parent.mkdir(parents=True, exist_ok=True)
    done = set(done_file.read_text().split()) if done_file.exists() else set()

    start = time.time()
    with open_graph() as graph:
        for n, contract in enumerate(split.contracts.values(), 1):
            if contract.id in done:
                continue
            relations = ingest_contract(graph, contract)
            with done_file.open("a") as f:
                f.write(contract.id + "\n")
            print(f"[{n}/{len(split.contracts)}] {contract.id}: {relations} relations", flush=True)
    print(f"ingested {args.split} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
