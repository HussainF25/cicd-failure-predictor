"""python -m cicd_predictor.pipeline_check path/to/workflow.yml [more.yml ...]"""
import sys

from cicd_predictor.pipeline_check import check_workflow

ICON = {"error": "[ERROR]", "warning": "[WARN] ", "tip": "[TIP]  "}


def main() -> int:
    worst = 0
    for path in sys.argv[1:]:
        res = check_workflow(open(path, encoding="utf-8").read())
        print(f"\n{path}: {res['verdict']}  (risk score {res['risk_score']}/100)\n  {res['headline']}")
        for f in res["findings"]:
            print(f"  {ICON[f['severity']]} {f['title']}" + (f"  [{f['where']}]" if f["where"] else ""))
            print(f"           why: {f['message']}\n           fix: {f['fix']}")
        worst = max(worst, 1 if res["verdict"] == "WILL FAIL" else 0)
    return worst


if __name__ == "__main__":
    sys.exit(main())
