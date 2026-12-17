#!/usr/bin/env bash
# Publish this folder as https://github.com/oussama123-ai/region-wise-observer-neural-monitor
# 1) Create the EMPTY repository first on GitHub (no README, no licence, no .gitignore): https://github.com/new
# 2) Authenticate once:  gh auth login   (or use a personal access token when git asks for a password)
set -euo pipefail
OWNER="oussama123-ai"; REPO="region-wise-observer-neural-monitor"
cd "$(dirname "$0")/.."
git init -b main
git add .
git commit -m "Initial release: pipeline, notebook, tests and reference results"
git remote add origin "https://github.com/${OWNER}/${REPO}.git"
git push -u origin main
# Release (this is what makes Zenodo mint a DOI, once the repository is switched on at https://zenodo.org/account/settings/github/)
if command -v gh >/dev/null 2>&1; then
  gh release create v1.0.0 --repo "${OWNER}/${REPO}" --title "v1.0.0" --notes "Companion code of the Cyber-Physical Systems submission: pipeline.py, executed notebook, tests and reference results."
else
  echo "gh not installed: create the release v1.0.0 by hand on https://github.com/${OWNER}/${REPO}/releases/new"
fi
