#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y python3 python3-venv python3-pip tesseract-ocr tesseract-ocr-ara tesseract-ocr-fra tesseract-ocr-eng antiword libreoffice-writer
else
  echo 'apt-get not found. Install Python 3, Tesseract with ara/fra/eng, antiword and LibreOffice manually.' >&2
  exit 1
fi

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo 'Installation completed. Run: ./run_linux.sh'
