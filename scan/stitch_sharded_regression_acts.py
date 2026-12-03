"""Merge the 5 per-task sharded regression-activation collections
(droid_regression_acts/{TaskName}/{normal,dark}/{module}/act_0000..0039.pt)
into the single unified chunk00 layout regression_analysis.py expects
(droid_regression_acts/chunk00/{normal,dark}/{module}/act_0000..0199.pt),
in the same task-major order as ALL_TASKS_IN_ORDER."""
import shutil
from pathlib import Path

BASE = Path("/data/home/sunsean/upstream_test/tier_a/droid_regression_acts")
TASKS_IN_ORDER = ["UnstackRubiksCubeTask", "MustardInRightBinTask", "RubiksCubeTask",
                  "MustardInLeftBinTask", "BananaOnPlateTask"]
PER_TASK_COUNT = 40  # 5 seeds * 8 substeps
CONDITIONS = ["normal", "dark"]


def main():
    out_dir = BASE / "chunk00"
    if out_dir.exists():
        raise RuntimeError(f"{out_dir} already exists -- refusing to overwrite, remove it first if intentional")

    # discover module names from the first task's normal dir
    first_task_dir = BASE / TASKS_IN_ORDER[0] / "normal"
    if not first_task_dir.exists():
        raise RuntimeError(f"missing {first_task_dir}; did all 5 jobs finish?")
    modules = sorted(p.name for p in first_task_dir.iterdir() if p.is_dir())
    print(f"found {len(modules)} modules: {modules}")

    for cond in CONDITIONS:
        for module in modules:
            dst = out_dir / cond / module
            dst.mkdir(parents=True, exist_ok=True)
            global_idx = 0
            for task in TASKS_IN_ORDER:
                src_dir = BASE / task / cond / module
                files = sorted(src_dir.glob("act_*.pt"))
                if len(files) != PER_TASK_COUNT:
                    raise RuntimeError(
                        f"{src_dir}: expected {PER_TASK_COUNT} files, found {len(files)}"
                    )
                for f in files:
                    shutil.copy2(f, dst / f"act_{global_idx:04d}.pt")
                    global_idx += 1
            print(f"  {cond}/{module}: wrote {global_idx} files")

    print("done. unified chunk00 ready at", out_dir)


if __name__ == "__main__":
    main()
