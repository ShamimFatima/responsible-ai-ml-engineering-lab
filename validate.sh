#!/usr/bin/env bash
cd "$HOME/ai-lab" || exit 1
source .venv/bin/activate
PASS=0; FAIL=0

check() {
  local desc="$1"; shift
  if "$@" >/dev/null 2>&1; then
    echo "[PASS] $desc"; PASS=$((PASS+1))
  else
    echo "[FAIL] $desc"; FAIL=$((FAIL+1))
  fi
}
py() { python -c "$1"; }

check 'Task 1: A* optimal and expands fewer nodes than BFS' py '
import json
r=json.load(open("reports/search_results.json"))
assert r["astar"]["cost"]==r["bfs"]["cost"]==30
assert r["astar"]["expanded"]<r["bfs"]["expanded"]'

check 'Task 2: datasets generated and loans de-duplicated' py '
import pandas as pd
d=pd.read_csv("data/loans_clean.csv")
assert d.shape==(5000,10) and d.duplicated().sum()==0
assert len(pd.read_csv("data/tickets.csv"))==2000
assert len(pd.read_csv("data/customers.csv"))==1200'

check 'Task 3: logistic regression beats dummy baseline' py '
import json
m=json.load(open("reports/baseline_metrics.json"))
assert m["logreg"]["roc_auc"] > m["dummy"]["roc_auc"] + 0.1'

check 'Task 4: overfitting, tuned model and lower threshold cost' py '
import json
o=json.load(open("reports/overfit.json"))
t=json.load(open("reports/tuning.json"))
assert [r for r in o["rows"] if r["depth"] is None][0]["gap"] > 0.2
assert t["test_auc"] > t["baseline_test_auc"]
assert t["test_cost_at_threshold"] < t["test_cost_at_0_5"]'

check 'Task 5: ticket classifier macro-F1 and routing' py '
import json
r=json.load(open("reports/ticket_metrics.json"))
assert r["test_macro_f1"] > 0.80
assert all(x["predicted"]==x["expected"] for x in r["new_tickets"])'

check 'Task 6: k-means selects k=4 with ARI > 0.8' py '
import json
s=json.load(open("reports/segments.json"))
assert s["best_k"]==4 and s["ari"] > 0.8'

check 'Task 7: fairness improved, gender excluded, model card written' py '
import json, os
f=json.load(open("reports/fairness.json"))
m=json.load(open("models/model_meta.json"))
assert f["fair"]["disparate_impact"] > f["original"]["disparate_impact"]
assert "gender" not in m["features"]
assert os.path.getsize("reports/model_card.md") > 0'

check 'Task 8: /health returns 200' bash -c '[ "$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health)" = "200" ]'

check 'Task 8: low-risk applicant approved' bash -c 'curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @service/sample_low.json | grep -q "\"approve\""'

check 'Task 8: high-risk applicant referred' bash -c 'curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @service/sample_high.json | grep -q "\"refer\""'

check 'Task 8: invalid input rejected with 422' bash -c '[ "$(curl -s -o /dev/null -w "%{http_code}" -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @service/sample_invalid.json)" = "422" ]'

check 'Task 8: container runs as non-root and is healthy' bash -c '[ "$(sudo docker exec loan-api id -u)" != "0" ] && [ "$(sudo docker inspect --format "{{.State.Health.Status}}" loan-api)" = "healthy" ]'

echo '-----------------------------------------'
echo "Passed: $PASS   Failed: $FAIL"
[ "$FAIL" -eq 0 ]
