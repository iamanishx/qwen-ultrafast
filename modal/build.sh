#!/usr/bin/env bash
# Release build with the noise filtered out; exits with cargo's status.
set -o pipefail
cargo build --release --keep-going 2>&1 | grep -v -E '^\s+(Compiling|Downloaded|Downloading|Locking|Adding)' | tail -150
