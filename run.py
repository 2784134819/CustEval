"""CustEval 一键运行入口。

用法:
  python run.py              # Mock 模式：评估 + 报告
  python run.py --real       # LLM 模式：需设置 API Key
  python run.py --validate   # 额外运行验证检查
"""

import sys

from eval_pipeline import run as run_eval
from generate_report import main as run_report
from validate import main as run_validate


def main():
    use_mock = "--real" not in sys.argv
    do_validate = "--validate" in sys.argv

    mode = "Mock" if use_mock else "LLM API"
    print(f"CustEval — 客服自动回复质量评估")
    print(f"模式: {mode}\n")

    run_eval(mock=use_mock)
    print()
    run_report()

    if do_validate:
        print()
        run_validate()


if __name__ == "__main__":
    main()
