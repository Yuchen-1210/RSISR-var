import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import dist


def _now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _run(cmd: Iterable[str], cwd: Optional[Path] = None, timeout: int = 15) -> Dict[str, Any]:
    cmd = list(cmd)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {"cmd": cmd, "returncode": None, "stdout": "", "stderr": str(exc)}


def _git_root(start: Path) -> Path:
    result = _run(["git", "rev-parse", "--show-toplevel"], cwd=start, timeout=5)
    if result["returncode"] == 0 and result["stdout"]:
        return Path(result["stdout"]).resolve()
    return start.resolve()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _count_files(path: Path, limit: int = 100000) -> Dict[str, Any]:
    count = 0
    extensions: Dict[str, int] = {}
    truncated = False
    try:
        for root, _, files in os.walk(path):
            for fname in files:
                count += 1
                ext = Path(fname).suffix.lower() or "<none>"
                extensions[ext] = extensions.get(ext, 0) + 1
                if count >= limit:
                    truncated = True
                    raise StopIteration
    except StopIteration:
        pass
    except Exception as exc:
        return {"error": str(exc)}
    return {"file_count": count, "extensions": dict(sorted(extensions.items())), "truncated": truncated}


def _path_info(path_value: Any, base_dir: Path) -> Optional[Dict[str, Any]]:
    if path_value is None:
        return None
    path_text = str(path_value).strip()
    if not path_text:
        return None
    path = Path(path_text)
    if not path.is_absolute():
        path = base_dir / path
    info: Dict[str, Any] = {
        "input": path_text,
        "absolute": str(path.resolve(strict=False)),
        "exists": path.exists(),
    }
    try:
        if path.exists():
            stat = path.stat()
            info["mtime"] = datetime.datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds")
            if path.is_file():
                info["type"] = "file"
                info["bytes"] = stat.st_size
            elif path.is_dir():
                info["type"] = "dir"
                info.update(_count_files(path))
            else:
                info["type"] = "other"
    except Exception as exc:
        info["error"] = str(exc)
    return info


def _collect_paths(args: Any, repo_root: Path) -> Dict[str, Any]:
    names = [
        "train_data_path",
        "train_neg_data_path",
        "valid_data_path",
        "degradation_config_path",
        "vae_model_path",
        "var_pretrain_path",
        "var_test_path",
        "local_out_dir_path",
        "tb_log_dir_path",
        "log_txt_path",
        "last_ckpt_path",
    ]
    paths = {}
    for name in names:
        if hasattr(args, name):
            info = _path_info(getattr(args, name), repo_root)
            if info is not None:
                paths[name] = info
    return paths


def _collect_git(repo_root: Path, include_diff: bool) -> Dict[str, Any]:
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root, timeout=5)
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo_root, timeout=5)
    message = _run(["git", "log", "-1", "--pretty=%s"], cwd=repo_root, timeout=5)
    status = _run(["git", "status", "--short"], cwd=repo_root, timeout=10)
    diff_stat = _run(["git", "diff", "--stat"], cwd=repo_root, timeout=10)

    git_info = {
        "repo_root": str(repo_root),
        "branch": branch["stdout"],
        "commit": commit["stdout"],
        "commit_message": message["stdout"],
        "dirty": bool(status["stdout"]),
        "status_short": status["stdout"].splitlines() if status["stdout"] else [],
        "diff_stat": diff_stat["stdout"],
    }

    if include_diff:
        diff = _run(["git", "diff", "--no-ext-diff"], cwd=repo_root, timeout=20)
        git_info["diff"] = diff["stdout"]

    return git_info


def _collect_environment(record_system_info: bool) -> Dict[str, Any]:
    env = {
        "python": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "env": {
            k: v
            for k, v in sorted(os.environ.items())
            if k == "CUDA_VISIBLE_DEVICES"
            or k == "OMP_NUM_THREADS"
            or k.startswith("NCCL_")
            or k.startswith("TORCH_")
            or k.startswith("MASTER_")
            or k in {"RANK", "LOCAL_RANK", "WORLD_SIZE"}
        },
    }
    try:
        import torch

        env["torch"] = {
            "version": torch.__version__,
            "cuda": getattr(torch.version, "cuda", None),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
    except Exception as exc:
        env["torch"] = {"error": str(exc)}

    if record_system_info:
        smi = _run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            timeout=10,
        )
        topo = _run(["nvidia-smi", "topo", "-m"], timeout=10)
        env["nvidia_smi_query"] = smi["stdout"] if smi["returncode"] == 0 else smi["stderr"]
        env["nvidia_smi_topo"] = topo["stdout"] if topo["returncode"] == 0 else topo["stderr"]

    return env


def _markdown_table(rows: Iterable[Iterable[Any]]) -> str:
    lines = ["| Key | Value |", "|---|---|"]
    for key, value in rows:
        lines.append(f"| `{key}` | `{value}` |")
    return "\n".join(lines)


def _render_markdown(manifest: Dict[str, Any], diff_file: Optional[str]) -> str:
    args = manifest.get("args", {})
    git = manifest.get("git", {})
    env = manifest.get("environment", {})
    paths = manifest.get("paths", {})

    key_rows = [
        ("exp_name", args.get("exp_name")),
        ("train_data_path", args.get("train_data_path")),
        ("valid_data_path", args.get("valid_data_path")),
        ("degradation_config_path", args.get("degradation_config_path")),
        ("vae_model_path", args.get("vae_model_path")),
        ("var_pretrain_path", args.get("var_pretrain_path")),
        ("depth", args.get("depth")),
        ("batch_size", args.get("batch_size")),
        ("ac", args.get("ac")),
        ("glb_batch_size", args.get("glb_batch_size")),
        ("ep", args.get("ep")),
        ("tblr", args.get("tblr")),
        ("tlr", args.get("tlr")),
        ("fp16", args.get("fp16")),
        ("pn", args.get("pn")),
        ("data_load_reso", args.get("data_load_reso")),
    ]

    path_lines = []
    for name, info in paths.items():
        exists = "yes" if info.get("exists") else "no"
        detail = ""
        if info.get("type") == "dir":
            detail = f", files={info.get('file_count')}"
        elif info.get("type") == "file":
            detail = f", bytes={info.get('bytes')}"
        path_lines.append(f"- `{name}`: `{info.get('input')}` -> `{info.get('absolute')}` ({exists}{detail})")

    status_lines = git.get("status_short") or ["clean"]
    diff_note = f"- Diff snapshot: `{diff_file}`" if diff_file else "- Diff snapshot: not recorded"

    return "\n".join(
        [
            f"# Experiment: {args.get('exp_name', manifest.get('experiment_name', 'unknown'))}",
            "",
            "## Startup",
            "",
            f"- Started at: `{manifest.get('started_at')}`",
            f"- Output dir: `{manifest.get('output_dir')}`",
            f"- Working directory: `{env.get('cwd')}`",
            "",
            "## Intent",
            "",
            "- Question:",
            "- Hypothesis:",
            "- Expected signal:",
            "- Notes:",
            "",
            "## Command",
            "",
            "```bash",
            " ".join(env.get("argv", [])),
            "```",
            "",
            "## Key Settings",
            "",
            _markdown_table(key_rows),
            "",
            "## Paths",
            "",
            "\n".join(path_lines) if path_lines else "- No paths recorded",
            "",
            "## Git",
            "",
            f"- Repo: `{git.get('repo_root')}`",
            f"- Branch: `{git.get('branch')}`",
            f"- Commit: `{git.get('commit')}`",
            f"- Commit message: `{git.get('commit_message')}`",
            f"- Dirty at launch: `{git.get('dirty')}`",
            diff_note,
            "",
            "Status at launch:",
            "",
            "```text",
            "\n".join(status_lines),
            "```",
            "",
            "Diff stat at launch:",
            "",
            "```text",
            git.get("diff_stat") or "clean",
            "```",
            "",
            "## Environment",
            "",
            f"- Python: `{env.get('python_executable')}`",
            f"- Platform: `{env.get('platform')}`",
            f"- Torch: `{env.get('torch', {}).get('version')}`",
            f"- Torch CUDA: `{env.get('torch', {}).get('cuda')}`",
            f"- CUDA_VISIBLE_DEVICES: `{env.get('env', {}).get('CUDA_VISIBLE_DEVICES')}`",
            "",
            "Selected environment variables:",
            "",
            "```json",
            json.dumps(env.get("env", {}), indent=2, ensure_ascii=False),
            "```",
            "",
            "GPU query:",
            "",
            "```text",
            env.get("nvidia_smi_query", "not recorded"),
            "```",
            "",
            "## Outputs",
            "",
            "- Manifest: `experiment_manifest.json`",
            "- Events: `events.jsonl`",
            "- Log: `log.txt`",
            "- Stdout: `stdout.txt`",
            "- Stderr: `stderr.txt`",
            "- Last checkpoint: `ar-ckpt-last.pth`",
            "- Best checkpoints: `ar-ckpt-best*.pth`",
            "",
            "## Results",
            "",
            "- Best checkpoint:",
            "- Final metrics:",
            "- Visual conclusion:",
            "- Failure modes:",
            "",
        ]
    )


def write_startup_record(args: Any) -> None:
    if not getattr(args, "record_experiment", True):
        return
    if not dist.is_local_master():
        return

    out_dir = Path(args.local_out_dir_path).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = _git_root(Path.cwd())

    include_diff = bool(getattr(args, "record_git_diff", True))
    record_system_info = bool(getattr(args, "record_system_info", True))

    manifest = {
        "schema_version": 1,
        "experiment_name": getattr(args, "exp_name", "unknown"),
        "started_at": _now_iso(),
        "output_dir": str(out_dir),
        "args": args.state_dict(key_ordered=False) if hasattr(args, "state_dict") else vars(args),
        "git": _collect_git(repo_root, include_diff=include_diff),
        "environment": _collect_environment(record_system_info=record_system_info),
        "paths": _collect_paths(args, repo_root),
    }

    diff_file = None
    diff_text = manifest.get("git", {}).pop("diff", "")
    if include_diff and diff_text:
        diff_file = "git_diff.patch"
        (out_dir / diff_file).write_text(diff_text + "\n", encoding="utf-8")

    _write_json(out_dir / "experiment_manifest.json", manifest)

    md_path = out_dir / "experiment.md"
    if md_path.exists():
        md_path = out_dir / "experiment_auto.md"
    md_path.write_text(_render_markdown(manifest, diff_file), encoding="utf-8")

    print(f"[experiment] record written: {md_path}", flush=True)


def append_event(args: Any, event: str, payload: Optional[Dict[str, Any]] = None) -> None:
    if not getattr(args, "record_experiment", True):
        return
    if not dist.is_local_master():
        return

    out_dir = Path(args.local_out_dir_path).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    item = {
        "time": _now_iso(),
        "event": event,
        "payload": _jsonable(payload or {}),
    }
    with (out_dir / "events.jsonl").open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(item, ensure_ascii=False) + "\n")
