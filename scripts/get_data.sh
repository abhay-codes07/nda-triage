#!/usr/bin/env bash
# Download ContractNLI (CC BY 4.0, Koreeda & Manning 2021) into data/contract-nli/
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -f data/contract-nli/test.json ]; then
  echo "data already present"
  exit 0
fi

mkdir -p data
curl -sSL -o data/contract-nli.zip https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip
unzip -q -o data/contract-nli.zip -d data
rm -rf data/contract-nli.zip data/contract-nli/raw
echo "ContractNLI ready in data/contract-nli/"
