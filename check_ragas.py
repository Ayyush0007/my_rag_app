import ragas.evaluation
import inspect

# Read full imports from evaluation.py
with open(inspect.getsourcefile(ragas.evaluation)) as f:
    lines = f.readlines()

# Find Metric import
for i, line in enumerate(lines):
    if 'Metric' in line and 'import' in line:
        print(line, end='')

print("---")
# Find what Metric class actually is
from ragas.evaluation import aevaluate
import ragas.evaluation as ev
print("Metric in ev:", ev.Metric if hasattr(ev, 'Metric') else 'not found')

# Try all possible locations
for mod in ['ragas.metrics', 'ragas.metrics.base', 'ragas.metrics.collections.base']:
    try:
        m = __import__(mod, fromlist=['Metric'])
        print(f"{mod}.Metric:", m.Metric)
    except Exception as e:
        print(f"{mod}: {e}")