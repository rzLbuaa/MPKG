"""Two-attempt controlled debugging, with a separate grading boundary."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import uuid
from pathlib import Path

from .gateway import Endpoint
from .io import pack, rows
from .tutor import Tutor


def trace_details(code, trace):
    """Locate a reported line without evaluating learner code."""
    frames = re.findall(r'File "[^"]+", line (\d+)', trace)
    if not frames:
        return {}
    lineno = int(frames[-1])
    lines = code.splitlines()
    detail = {"line": lineno}
    if 1 <= lineno <= len(lines):
        detail["statement"] = lines[lineno - 1].strip()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return detail
    detail["names"] = sorted(
        {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.lineno == lineno}
    )
    return detail


# The runner has no access to the expected output or the host course directory.
_RUNNER = """
import json,sys,resource,subprocess,tempfile
item=json.load(sys.stdin)
with open('/tmp/answer.py','w',encoding='utf8') as f:
    f.write(item['code'])
def limits():
    resource.setrlimit(resource.RLIMIT_FSIZE,(131072,131072))
    resource.setrlimit(resource.RLIMIT_CPU,(2,2))
with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
    try:
        proc=subprocess.run([sys.executable,'-I','-B','/tmp/answer.py'],
            input=item['stdin'].encode(),stdout=stdout,stderr=stderr,timeout=3,preexec_fn=limits)
        stdout.seek(0)
        stderr.seek(0)
        answer={'exit':proc.returncode,'stdout':stdout.read(131072).decode('utf8','replace'),
                'error':stderr.read(8192).decode('utf8','replace')}
    except subprocess.TimeoutExpired:
        answer={'exit':-1,'error':'Time limit exceeded','stdout':''}
print(json.dumps(answer))
"""


class Judge:
    """Compare outputs locally or delegate to a course grading service."""

    def __init__(self, data: Path, cfg):
        self.cfg = cfg
        self.service = Endpoint("MPKG_JUDGE_URL", cfg.get("timeout", 60), "MPKG_JUDGE_KEY")
        self.suites = {}
        self.repairs = {}
        if cfg["judge"] == "docker":
            for row in rows(data / "tests.jsonl"):
                task = row["task"]
                if task in self.suites or not row["tests"]:
                    raise ValueError("Expected one nonempty test suite per task")
                self.suites[task] = row["tests"]
        elif cfg["judge"] != "http":
            raise ValueError("judge must be docker or http")
        if cfg["repair"] == "recorded":
            for r in rows(data / "repairs.jsonl"):
                key = (r["id"], r["method"], r["attempt"])
                if key in self.repairs:
                    raise ValueError("Duplicate repair")
                self.repairs[key] = r["code"]
        elif cfg["repair"] != "model":
            raise ValueError("repair must be recorded or model")

    def grade(self, task, code):
        if self.cfg["judge"] == "http":
            obj = self.service.post("/grade", {"task": task, "code": code})
            if not isinstance(obj["passed"], bool) or not isinstance(obj["trace"], str):
                raise ValueError("Grading response requires Boolean passed and string trace")
            return obj["passed"], obj["trace"]
        for test in self.suites[task]:
            name = "mpkg-" + uuid.uuid4().hex
            cmd = [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "-i",
                "--name",
                name,
                "--network=none",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--read-only",
                "--pids-limit=16",
                "--cpus=1",
                "--memory=256m",
                "--user=65534:65534",
                "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=8m,mode=1777",
                self.cfg["image"],
                "python",
                "-I",
                "-B",
                "-c",
                _RUNNER,
            ]
            try:
                response = subprocess.run(
                    cmd,
                    input=pack({"code": code, "stdin": test["stdin"]}),
                    text=True,
                    capture_output=True,
                    check=True,
                    timeout=20,
                    encoding="utf-8",
                )
            except subprocess.TimeoutExpired:
                subprocess.run(
                    ["docker", "rm", "-f", name], capture_output=True, timeout=10, check=False
                )
                raise
            result = json.loads(response.stdout)
            if result["exit"]:
                return False, result["error"] or "Abnormal exit"
            if result["stdout"].rstrip() != test["stdout"].rstrip():
                return False, test.get("feedback", "Output differs from the required result.")
        return True, ""

    def repair(self, api, case, method, attempt, code, trace, hint, seed):
        if self.cfg["repair"] == "recorded":
            return self.repairs[(case["id"], method, attempt)]
        prompt = (
            "Revise the program as a student using the task, diagnostic and tutor hint. "
            'Return only JSON {"code":"complete revised Python source"}.\n'
            + pack(
                {
                    "task": case["text"],
                    "constraints": case.get("constraints", ""),
                    "code": code,
                    "diagnostic": trace,
                    "hint": hint,
                }
            )
        )
        return Tutor(api, seed).call("repair", prompt)["code"]


def simulate(engine, api, judge, case, method, seed):
    code, trace = case["code"], case["trace"]
    if judge.cfg.get("check_original", True):
        passed, _ = judge.grade(case["task"], code)
        if passed:
            raise ValueError(f"Initial submission already passes: {case['id']}")
    hints = []
    details = []
    first = second = None
    for attempt in (1, 2):
        structured = trace_details(code, trace) if method in {"structured", "full"} else {}
        error_type = case.get("error_type", "")
        last = trace.strip().splitlines()
        if attempt > 1:
            error_type = last[-1].split(":", 1)[0] if last else ""
        query = {
            **case,
            "error_type": error_type,
            "text": pack(
                {"task": case["text"], "program": code, "trace": trace, "location": structured}
            ),
        }
        query.pop("vector", None)
        r = {"units": [], "paths": [], "state": {}}
        if method == "interpreter":
            hint = trace
        else:
            if method != "llm":
                r = engine.retrieve(query, "full" if method == "full" else "private")
            style = "debug" if method == "full" else method
            hint = Tutor(api, seed).answer(query, r, verify=method == "full", style=style)["answer"]
        hints.append(hint)
        details.append(
            {
                "question": query["text"],
                "units": r["units"],
                "paths": r["paths"],
                "state": r["state"],
            }
        )
        code = judge.repair(api, case, method, attempt, code, trace, hint, seed + attempt)
        if not isinstance(code, str):
            raise TypeError("A repair must contain Python source")
        passed, trace = judge.grade(case["task"], code)
        if attempt == 1:
            first = passed
        else:
            second = passed
        if passed:
            break
    return {
        **details[0],
        "method": method,
        "id": case["id"],
        "answer": hints[0],
        "first": first,
        "second": second,
        "error_type": case.get("error_type", ""),
        "error_group": case.get("error_group", case.get("error_type", "")),
        "followup": ({**details[1], "answer": hints[1]} if len(details) > 1 else None),
    }
