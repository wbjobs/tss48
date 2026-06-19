import io
import os
import signal
import subprocess
import sys
import tempfile
import traceback
from typing import Dict, Optional, Tuple

from config import Config


class CodeExecutor:
    def __init__(self):
        self.timeout = Config.CODE_EXEC_TIMEOUT
        self.max_output_length = Config.CODE_MAX_OUTPUT_LENGTH
        self.safe_modules = {
            "math",
            "statistics",
            "numpy",
            "pandas",
            "datetime",
            "time",
            "json",
            "re",
            "collections",
            "itertools",
            "functools",
            "operator",
            "random",
            "decimal",
            "fractions",
            "typing",
        }
        self._setup_allowed_builtins()

    def _setup_allowed_builtins(self) -> None:
        import builtins
        allowed = {}
        for name in dir(builtins):
            if name.startswith("__"):
                continue
            if name in ("open", "eval", "exec", "compile", "exit", "quit"):
                continue
            allowed[name] = getattr(builtins, name)
        allowed["print"] = print
        allowed["range"] = range
        allowed["len"] = len
        allowed["sum"] = sum
        allowed["max"] = max
        allowed["min"] = min
        allowed["abs"] = abs
        allowed["round"] = round
        allowed["int"] = int
        allowed["float"] = float
        allowed["str"] = str
        allowed["list"] = list
        allowed["dict"] = dict
        allowed["set"] = set
        allowed["tuple"] = tuple
        allowed["bool"] = bool
        self.allowed_builtins = allowed

    def _import_filter(self, name: str, *args, **kwargs):
        if name.split(".")[0] not in self.safe_modules:
            raise ImportError(f"模块 '{name}' 不允许在安全沙箱中使用")
        return __import__(name, *args, **kwargs)

    def _run_subprocess(self, code: str, inputs: Optional[Dict] = None) -> Tuple[str, str, int]:
        inputs = inputs or {}

        exec_code = f"""
import sys
import io
import json

sys.stdout = io.StringIO()
sys.stderr = io.StringIO()

_INPUTS = {json.dumps(inputs, ensure_ascii=False)}

{code}

print()
print("[EXECUTION_END]")
"""

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(exec_code)
            temp_path = f.name

        try:
            result = subprocess.run(
                [sys.executable, temp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                encoding="utf-8",
            )
            stdout = result.stdout
            stderr = result.stderr
            returncode = result.returncode
        except subprocess.TimeoutExpired as e:
            stdout = e.stdout.decode("utf-8", errors="replace") if e.stdout else ""
            stderr = f"代码执行超时（超过 {self.timeout} 秒）"
            if e.stderr:
                stderr += "\n" + e.stderr.decode("utf-8", errors="replace")
            returncode = -1
        except Exception as e:
            stdout = ""
            stderr = f"执行错误: {str(e)}"
            returncode = -2
        finally:
            try:
                os.unlink(temp_path)
            except Exception:
                pass

        if "[EXECUTION_END]" in stdout:
            stdout = stdout.split("[EXECUTION_END]")[0].rstrip()

        if len(stdout) > self.max_output_length:
            stdout = stdout[: self.max_output_length] + "\n... [输出已截断]"

        return stdout.strip(), stderr.strip(), returncode

    def _run_inprocess(self, code: str, inputs: Optional[Dict] = None) -> Tuple[str, str, int]:
        inputs = inputs or {}
        output_buffer = io.StringIO()
        error_buffer = io.StringIO()

        safe_globals = {
            "__builtins__": self.allowed_builtins,
            "__import__": self._import_filter,
            "INPUTS": inputs,
            "print": lambda *args, **kwargs: print(
                *args, file=output_buffer, **kwargs
            ),
        }

        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = output_buffer
        sys.stderr = error_buffer

        try:
            exec(code, safe_globals, {})
            returncode = 0
        except TimeoutError:
            error_buffer.write(f"代码执行超时（超过 {self.timeout} 秒）")
            returncode = -1
        except Exception as e:
            tb_lines = traceback.format_exc().split("\n")
            relevant_tb = []
            for line in tb_lines:
                if "<string>" in line or "File" in line:
                    relevant_tb.append(line)
                elif line.strip() and not relevant_tb:
                    continue
                else:
                    relevant_tb.append(line)
            error_msg = f"{type(e).__name__}: {str(e)}"
            if relevant_tb:
                error_msg += "\n" + "\n".join(relevant_tb[-5:])
            error_buffer.write(error_msg)
            returncode = -2
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        stdout = output_buffer.getvalue().strip()
        stderr = error_buffer.getvalue().strip()

        if len(stdout) > self.max_output_length:
            stdout = stdout[: self.max_output_length] + "\n... [输出已截断]"

        return stdout, stderr, returncode

    def execute(
        self,
        code: str,
        inputs: Optional[Dict] = None,
        use_subprocess: bool = True,
    ) -> Dict:
        code = code.strip()
        if not code:
            return {
                "success": False,
                "stdout": "",
                "stderr": "没有可执行的代码",
                "returncode": -3,
                "code": code,
            }

        if "import os" in code or "from os" in code:
            return {
                "success": False,
                "stdout": "",
                "stderr": "安全警告：不允许导入 os 模块",
                "returncode": -4,
                "code": code,
            }
        if "import sys" in code or "from sys" in code:
            if "sys.stdout" not in code and "sys.stderr" not in code:
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": "安全警告：不允许导入 sys 模块",
                    "returncode": -4,
                    "code": code,
                }

        if use_subprocess:
            stdout, stderr, returncode = self._run_subprocess(code, inputs)
        else:
            stdout, stderr, returncode = self._run_inprocess(code, inputs)

        return {
            "success": returncode == 0,
            "stdout": stdout,
            "stderr": stderr,
            "returncode": returncode,
            "code": code,
        }
