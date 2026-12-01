"""
run_lab3.py - Chạy TOÀN BỘ Lab 3A (Exercise 1: Sentiment Analysis with Hugging Face) bằng một lần bấm Run:
  1. Cài các thư viện còn thiếu (transformers, torch, datasets, evaluate, ...)
  2. Chạy notebook 01 (EDA) và 02 (kiểm tra tiền xử lý + tokenizer) -> lưu luôn kết quả vào notebook
  3. python main.py: 4 bước Exercise 1 với câu mẫu + đánh giá 3 model pretrained trên dataset
  4. Chạy notebook 03 (4 bước Exercise 1, so sánh model, bảng loss/accuracy, phân tích lỗi)
Mọi thông báo được ghi vào run_lab3.log (cùng thư mục với file này).
"""

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "sentiment_analysis_project"
LOG = HERE / "run_lab3.log"
STATUS = HERE / "run_lab3_status.json"

ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1",
           TQDM_MININTERVAL="20")   # thanh tiến trình cập nhật 20 giây/lần cho log gọn


def log(msg: str) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(step: str, state: str, **extra) -> None:
    data = {}
    if STATUS.exists():
        try:
            data = json.loads(STATUS.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[step] = {"state": state, "time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", **extra}
    STATUS.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run(cmd, cwd=PROJECT) -> int:
    """Chạy lệnh con, in + ghi log từng dòng (kể cả dòng thanh tiến trình dùng \\r)."""
    log("$ " + " ".join(str(c) for c in cmd))
    proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=ENV, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    fd = proc.stdout.fileno()
    buf = b""
    while True:
        chunk = os.read(fd, 4096)   # trả về ngay khi có dữ liệu -> log không bị dồn
        if not chunk:
            break
        buf += chunk
        parts = re.split(rb"[\r\n]", buf)
        buf = parts.pop()
        for p in parts:
            line = p.decode("utf-8", errors="replace").rstrip()
            if line.strip():
                log("   " + line)
    if buf.strip():
        log("   " + buf.decode("utf-8", errors="replace").rstrip())
    code = proc.wait()
    log(f"-> mã thoát {code}")
    return code


def version_ok(module: str, minimum: str) -> bool:
    try:
        m = importlib.import_module(module)
    except Exception:
        return False
    if not minimum:
        return True
    def parse(v):
        return tuple(int(x) for x in re.findall(r"\d+", v)[:3])
    return parse(getattr(m, "__version__", "0")) >= parse(minimum)


def install_requirements() -> None:
    need = []
    for module, pip_name, minimum in [
        ("transformers", "transformers", "4.40"),
        ("datasets", "datasets", "2.14"), ("evaluate", "evaluate", "0.4"),
        ("sklearn", "scikit-learn", "1.3"), ("pandas", "pandas", "2.0"),
        ("matplotlib", "matplotlib", "3.7"), ("nbformat", "nbformat", ""),
        ("nbclient", "nbclient", ""), ("ipykernel", "ipykernel", ""), ("ipywidgets", "ipywidgets", ""),
    ]:
        if not version_ok(module, minimum):
            need.append(f"{pip_name}>={minimum}" if minimum else pip_name)
    if not version_ok("torch", "2.1"):
        need.append("torch>=2.1")
    if need:
        log("Cài các thư viện còn thiếu / quá cũ: " + ", ".join(need))
        code = run([sys.executable, "-m", "pip", "install", "-U", *need], cwd=HERE)
        if code != 0:
            raise SystemExit("Cài thư viện thất bại, xem run_lab3.log")
    else:
        log("Đã có đủ thư viện.")


def execute_notebook(name: str) -> None:
    """Chạy notebook bằng đúng trình Python đang chạy file này, lưu kết quả vào chính notebook đó."""
    import nbformat
    from jupyter_client.kernelspec import KernelSpec
    from jupyter_client.manager import KernelManager
    from nbclient import NotebookClient

    path = PROJECT / "notebooks" / name
    log(f"Chạy notebook {name} ...")
    nb = nbformat.read(path, as_version=4)
    km = KernelManager()
    km._kernel_spec = KernelSpec(argv=[sys.executable, "-m", "ipykernel_launcher", "-f",
                                       "{connection_file}"],
                                 display_name="Python 3", language="python", name="python3")
    t0 = time.time()
    try:
        NotebookClient(nb, km=km, timeout=None, allow_errors=False,
                       resources={"metadata": {"path": str(path.parent)}}).execute()
    finally:
        nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                                     "name": "python3"}
        nbformat.write(nb, path)
    log(f"Xong {name} sau {time.time() - t0:.0f}s (đã lưu kết quả vào notebook)")


def exercise1_and_evaluate() -> None:
    """4 bước Exercise 1 với câu mẫu + đánh giá các model pretrained trên dataset."""
    if run([sys.executable, "main.py"]) != 0:
        raise SystemExit("main.py bị lỗi, xem run_lab3.log")


def main() -> None:
    LOG.write_text("", encoding="utf-8")
    STATUS.write_text("{}", encoding="utf-8")
    log("=" * 70)
    log("LAB 3A - CHẠY TOÀN BỘ")
    log(f"Python: {sys.executable} ({sys.version.split()[0]})")
    log("=" * 70)

    steps = [
        ("1_install", install_requirements),
        ("2_notebook_01", lambda: execute_notebook("01_eda_walkthrough.ipynb")),
        ("3_notebook_02", lambda: execute_notebook("02_preprocessing_check.ipynb")),
        ("4_main_exercise1_evaluate", exercise1_and_evaluate),
        ("5_notebook_03", lambda: execute_notebook("03_inference_demo.ipynb")),
    ]
    for step, fn in steps:
        status(step, "running")
        log(f"----- {step} -----")
        t0 = time.time()
        try:
            fn()
        except BaseException as e:  # noqa: BLE001
            status(step, "failed", error=f"{type(e).__name__}: {e}")
            log(f"LỖI ở bước {step}: {type(e).__name__}: {e}")
            raise
        status(step, "done", seconds=round(time.time() - t0))

    log("=" * 70)
    log("HOÀN TẤT TẤT CẢ CÁC BƯỚC")
    log("Kết quả: sentiment_analysis_project/outputs/results_summary.md")
    log("=" * 70)


if __name__ == "__main__":
    main()
