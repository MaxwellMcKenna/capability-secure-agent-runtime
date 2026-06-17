#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="${LAB_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

step() {
  echo
  echo "==> $1"
}

apt_install() {
  sudo apt-get install -y "$@"
}

step "Installing base apt tools"
sudo apt-get update
apt_install ca-certificates curl gnupg software-properties-common

step "Installing Python 3.13 from deadsnakes PPA"
if command -v python3.13 >/dev/null 2>&1; then
  echo "python3.13 already installed"
else
  if ! grep -R "ppa.launchpadcontent.net/deadsnakes/ppa" /etc/apt/sources.list /etc/apt/sources.list.d >/dev/null 2>&1; then
    sudo add-apt-repository -y ppa:deadsnakes/ppa
  else
    echo "deadsnakes PPA already configured"
  fi
  sudo apt-get update
  apt_install python3.13 python3.13-dev python3.13-venv
fi

step "Ensuring pip for Python 3.13"
if python3.13 -m pip --version >/dev/null 2>&1; then
  echo "pip already available for python3.13"
else
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
  sudo python3.13 /tmp/get-pip.py
fi

step "Installing Node.js 22 from NodeSource"
NODE_MAJOR=""
if command -v node >/dev/null 2>&1; then
  NODE_MAJOR="$(node --version | sed -E 's/^v([0-9]+).*/\1/')"
fi
if [ "${NODE_MAJOR}" = "22" ]; then
  echo "Node.js 22 already installed"
else
  curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
  apt_install nodejs
fi

step "Installing lab in editable mode"
python3.13 -m pip install --upgrade pip
python3.13 -m pip install -e "${LAB_ROOT}"

step "Installing Claude Code CLI"
if command -v claude >/dev/null 2>&1; then
  echo "claude already installed"
else
  sudo npm install -g @anthropic-ai/claude-code
fi

step "Installing Codex CLI"
if command -v codex >/dev/null 2>&1; then
  echo "codex already installed"
else
  sudo npm install -g @openai/codex
fi

step "Verifying tools"
python3.13 --version
claude --version
codex --version

echo
echo "VM READY"
