"""Tasks that wait for tasks of their own do not hold up the pool: a tree with more folders than there are workers."""
import os
import subprocess
import sys

_CODE = """
import os, sys
from m00nny_utils.system.path_tree import PathTree
from m00nny_utils.system.task_pool import Task
hold = Task(target=int)
for _ in range(30): assert len(list(PathTree(sys.argv[1], depth_limit=10))) == 4 * os.cpu_count()
print("done", flush=True); os._exit(0)
"""


def test_more_folders_than_workers(tmp_path):
    for _n in range(4 * os.cpu_count()):
        (tmp_path / str(_n) / "a" / "b").mkdir(parents=True)
        (tmp_path / str(_n) / "a" / "b" / "x").write_text("1")
    _run = subprocess.run([sys.executable, "-c", _CODE, str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert "done" in _run.stdout, _run.stderr
