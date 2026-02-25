#!/bin/bash
# Test runner for tts-batch
# Usage: ./scripts/test.sh

set -e

cd "$(dirname "$0")/.."

echo "=========================================="
echo "Running tts-batch tests"
echo "=========================================="

python scripts/test_simple.py

echo ""
echo "Tests complete!"
