#!/bin/bash
# run_ci.sh  -  Run this before every deployment or after every change

echo '================================================'
echo 'Running RAG Quality Evaluation (CI Gate)'
echo '================================================'

python evaluate.py
EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ''
    echo 'CI GATE: PASSED - this change is safe to merge/deploy'
else
    echo ''
    echo 'CI GATE: FAILED - do not deploy until quality is restored'
    echo 'Tip: check which metric failed and review recent changes'
fi

exit $EXIT_CODE
