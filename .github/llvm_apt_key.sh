#!/bin/bash
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# Installs the signing key of apt.llvm.org for apt, if it is the one expected:
# a file holding that one primary key, by its fingerprint.
set -euo pipefail
want=6084F3CF814B57C1CF12EFD515CF4D18AF4F7421
key=$(mktemp)
trap 'rm -f "$key"' EXIT
wget --max-redirect=0 -qO "$key" https://apt.llvm.org/llvm-snapshot.gpg.key
got=$(gpg --show-keys --with-colons "$key" | awk -F: '$1 == "pub" {p = 1; next} p && $1 == "fpr" {print $10; p = 0}')
if [ "$got" != "$want" ]; then
    echo "llvm_apt_key.sh: key of apt.llvm.org: expected $want, got: $got" >&2
    exit 1
fi
sudo install -m 644 "$key" /etc/apt/trusted.gpg.d/apt.llvm.org.asc
