#!/bin/bash
# ci_gate.sh  -  Full CI pipeline for RAG quality
# Run this before every deployment or after every change

set -e  # Exit immediately if any command fails

echo '================================================'
echo 'RAG Quality CI Gate'
echo "Date: $(date)"
echo '================================================'

# Step 1: Check dependencies are available
echo ''
echo '[1/3] Checking environment...'
python3 -c "import langchain, langfuse, ragas; print('  Dependencies OK')"

# Step 2: Run RAGAS evaluation on golden dataset
echo ''
echo '[2/3] Running RAGAS evaluation on golden dataset...'
# We use 'python3' to be safe, or just 'python' if in venv
python3 evaluate.py || EVAL_EXIT=$?

# Capture exit code if it failed (evaluate.py exits with 1 on fail)
if [ -z "$EVAL_EXIT" ]; then
    EVAL_EXIT=0
fi

# Step 3: Print metrics summary
echo ''
echo '[3/3] Current metrics snapshot (last queries):'
python3 metrics.py

# Final gate decision
echo ''
echo '================================================'
if [ $EVAL_EXIT -eq 0 ]; then
    echo 'CI GATE: PASSED'
    echo 'Quality above threshold. Safe to deploy.'
else
    echo 'CI GATE: FAILED'
    echo 'Quality regression detected. Do not deploy.'
    echo 'Check evaluate.py output above for which metric failed.'
fi
echo '================================================'

exit $EVAL_EXIT
