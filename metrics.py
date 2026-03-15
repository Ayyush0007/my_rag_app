# metrics.py  -  Phase 2: Compute metrics from trace logs
import json, os
import statistics
from datetime import datetime

METRICS_LOG = 'metrics_log.json'

def load_log() -> list:
    if not os.path.exists(METRICS_LOG):
        return []
    with open(METRICS_LOG) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []

def log_query(latency_s: float, cost_usd: float, found: bool, chunks: int):
    '''Call this after every query to build up your metrics log.'''
    log = load_log()
    log.append({
        'timestamp':  datetime.now().isoformat(),
        'latency_s':  latency_s,
        'cost_usd':   cost_usd,
        'found':      found,
        'chunks_used': chunks,
    })
    with open(METRICS_LOG, 'w') as f:
        json.dump(log, f, indent=2)

def percentile(data: list, p: float) -> float:
    '''Calculate the p-th percentile of a list.'''
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    idx = min(idx, len(sorted_data) - 1)
    return round(sorted_data[idx], 3)

def print_dashboard():
    log = load_log()
    if not log:
        print('No metrics yet. Run monitored_ask.py and ask some questions first.')
        return

    latencies  = [e['latency_s'] for e in log]
    costs      = [e['cost_usd']  for e in log]
    found_list = [e['found']     for e in log]
    total      = len(log)
    found_count = sum(found_list)

    print()
    print('=' * 55)
    print('  RAG METRICS DASHBOARD')
    print(f'  Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    print(f'  Total queries logged: {total}')
    print('=' * 55)

    print('\n  LATENCY')
    print(f'  Average:  {round(statistics.mean(latencies), 3)}s')
    print(f'  P50:      {percentile(latencies, 50)}s  (typical user experience)')
    print(f'  P95:      {percentile(latencies, 95)}s  (worst 5% of queries)')
    print(f'  Min/Max:  {min(latencies)}s / {max(latencies)}s')

    print('\n  COST')
    total_cost = sum(costs)
    avg_cost   = total_cost / total if total else 0
    print(f'  Avg cost per query: ${round(avg_cost, 6)}')
    print(f'  Total cost so far:  ${round(total_cost, 4)}')
    projected_1k = avg_cost * 1000
    print(f'  Projected per 1000 queries: ${round(projected_1k, 2)}')

    print('\n  QUALITY')
    citation_rate = found_count / total * 100 if total else 0
    failure_rate  = (total - found_count) / total * 100 if total else 0
    print(f'  Citation rate:  {round(citation_rate, 1)}%  (answers with real sources)')
    print(f'  Failure rate:   {round(failure_rate, 1)}%  (ANSWER_NOT_FOUND responses)')

    print('\n  RECENT QUERIES (last 5)')
    for entry in log[-5:]:
        ts     = entry['timestamp'][:16]
        status = 'FOUND' if entry['found'] else 'NOT FOUND'
        print(f'  {ts}  {entry["latency_s"]}s  ${entry["cost_usd"]}  {status}')

    print('=' * 55)

if __name__ == '__main__':
    print_dashboard()
