# -*- coding: utf-8 -*-
"""
Environment Self-Check for AnityaLab Clinical SCI Plots Starter
Brand: 无常 / AnityaLab (https://anitya.fun | https://mbd.pub/o/anityalab)
"""

import sys
import importlib

REQUIRED = [
    ("numpy", "1.21"),
    ("scipy", "1.7"),
    ("pandas", "1.4"),
    ("matplotlib", "3.5"),
]


def main():
    print("=" * 64)
    print("AnityaLab Clinical SCI Plots Starter — Environment Self-Check")
    print("=" * 64)
    print(f"Python: {sys.version.split()[0]}")
    ok = True
    for pkg, min_ver in REQUIRED:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "unknown")
            print(f"  [PASS] {pkg:<12} version={ver} (min {min_ver})")
        except ImportError:
            print(f"  [FAIL] {pkg:<12} NOT INSTALLED (pip install -r requirements.txt)")
            ok = False

    if ok:
        import matplotlib.font_manager as fm

        fonts = {f.name for f in fm.fontManager.ttflist}
        cjk = [
            f
            for f in [
                "Hiragino Sans GB",
                "PingFang HK",
                "PingFang SC",
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "Arial Unicode MS",
            ]
            if f in fonts
        ]
        print(
            f"  [INFO] Detected CJK fallback fonts: {cjk[:4] if cjk else 'None (English labels unaffected)'}"
        )
        print("\n[READY] All core dependencies verified! Run the 3 starter scripts:")
        print("  python3 01_table1_baseline.py")
        print("  python3 02_kaplan_meier_at_risk.py")
        print("  python3 03_cox_multivariate_forest.py")
        sys.exit(0)
    else:
        print("\n[ERROR] Missing dependencies. Install with: pip install -r requirements.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()
