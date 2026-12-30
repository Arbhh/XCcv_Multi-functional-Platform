"""wheel/sdist 内容断言门：单一发行包（xccv）的构成边界（包数据必含、禁入物零容忍）。

用法：
  python tools/check_wheel_contents.py <产物路径...>
  python tools/check_wheel_contents.py            # 默认检查 dist/ 下全部产物

检查项（单包口径：引擎代码随主包分发，`xccv-engine` 命令行入口随包提供）：
- wheel：引擎代码全量随包（与源码树 xccv/engine 一致，防排除面误伤）；引擎
  运行时权重二进制零混入；包数据齐全（locales/flow_templates/defectgen web/
  service 静态与 C#/assets）；前端构建树/测试数据/缓存零混入；METADATA 基础
  依赖钉版与 pyproject 一致、无跨包依赖；console_scripts 入口 xccv + xccv-engine。
- sdist：可复现构建所需文件齐全（xccv 全量含引擎、locales、依赖清单），禁入
  物同上。

版本单源：xccv/__init__.py::__version__（hatchling 动态读取，sdist/wheel 元数据
须与之一致）。
"""

from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

WEBAPP_JUNK_DIRS = (
    "xccv/webapp/src/", "xccv/webapp/src-tauri/", "xccv/webapp/node_modules/",
    "xccv/webapp/dist/", "xccv/webapp/e2e/", "xccv/webapp/public/",
    "xccv/webapp/scripts/", "xccv/webapp/tools/",
    "xccv/webapp/playwright-report/", "xccv/webapp/test-results/",
)
JUNK_SUFFIXES = (".log", ".env", ".bak", ".orig", ".tmp", ".swp", ".swo",
                 ".pem", ".key", ".pyo", ".pyc")


def _junk_member(name: str) -> str:
    """未跟踪/临时/密钥类成员零容忍（旧缺陷：.env/.log 随 wheel/sdist 发布）。"""
    base = name.rsplit("/", 1)[-1]
    if any(part.startswith(".") for part in name.split("/") if part):
        return "点文件/隐藏目录"
    low = base.lower()
    if base.endswith("~") or low.endswith(JUNK_SUFFIXES) \
            or low.startswith(".env"):
        return "临时/日志/密钥类文件"
    return ""


def package_version() -> str:
    text = (ROOT / "xccv" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.M)
    if not m:
        raise SystemExit("无法从 xccv/__init__.py 读取 __version__")
    return m.group(1)


def base_dependency_pins() -> dict[str, str]:
    """pyproject 的基础依赖钉版（规范化为小写包名）。"""
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pins: dict[str, str] = {}
    for req in data["project"]["dependencies"]:
        name, _, ver = req.partition("==")
        pins[name.strip().lower()] = ver.strip()
    return pins


def _members(artifact: Path) -> list[str]:
    if artifact.suffix == ".whl":
        with zipfile.ZipFile(artifact) as zf:
            return [n for n in zf.namelist() if not n.endswith("/")]
    with tarfile.open(artifact) as tf:
        return [m.name for m in tf.getmembers() if m.isfile()]


def _read_text(artifact: Path, name: str) -> str:
    if artifact.suffix == ".whl":
        with zipfile.ZipFile(artifact) as zf:
            for n in zf.namelist():
                if n == name or n.endswith("/" + name):
                    return zf.read(n).decode("utf-8")
    with tarfile.open(artifact) as tf:
        for m in tf.getmembers():
            if m.name.endswith(name):
                fh = tf.extractfile(m)
                if fh is not None:
                    return fh.read().decode("utf-8")
    raise KeyError(name)


def _entry_points(artifact: Path) -> str:
    for n in _members(artifact):
        if n.endswith("entry_points.txt"):
            return _read_text(artifact, n)
    return ""


def _fail(errors: list[str], label: str) -> None:
    print(f"[FAIL] {label}")
    for e in errors:
        print(f"       - {e}")


def check_wheel(artifact: Path, ver: str) -> bool:
    errors: list[str] = []
    names = _members(artifact)
    have = set(names)
    for req in ("xccv/__init__.py", "xccv/cli.py", "xccv/app_paths.py",
                "xccv/engine/__init__.py", "xccv/engine/cli.py"):
        if req not in have:
            errors.append(f"缺必要成员 {req}")
    # 引擎代码全量随包（与源码树一致）
    for p in sorted((ROOT / "xccv" / "engine").rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if "__pycache__" in rel:
            continue
        if rel not in have:
            errors.append(f"wheel 缺引擎源文件 {rel}")
    for p in sorted((ROOT / "xccv" / "engine" / "models" / "configs").glob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if rel not in have:
            errors.append(f"wheel 缺引擎配置 {rel}")
    for n in names:
        if n.startswith("xccv/engine/weights/") and not n.endswith(".py"):
            errors.append(f"权重二进制混入（运行时显式下载口径）：{n}")
        if "__pycache__" in n or n.endswith(".pyc"):
            errors.append(f"缓存成员混入：{n}")
        if any(n.startswith(d) for d in WEBAPP_JUNK_DIRS):
            errors.append(f"前端构建树混入：{n}")
        if "/testdata/" in n:
            errors.append(f"测试数据混入：{n}")
        junk = _junk_member(n)
        if junk:
            errors.append(f"{junk}混入：{n}")
    for probe, label in (
        ("xccv/webapp/locales/zh/", "前端语言包 locales/zh"),
        ("xccv/modeltools/web/", "旧版画布页 modeltools/web"),
        ("xccv/modeltools/flow_templates/", "流程模板 flow_templates"),
        ("xccv/defectgen/web/", "缺陷合成页 defectgen/web"),
        ("xccv/assets/", "资源 assets"),
        ("xccv/service/api/static/", "服务静态资源"),
        ("xccv/service/csharp/", "C# 源码示例"),
    ):
        if not any(n.startswith(probe) for n in names):
            errors.append(f"缺包数据：{label}（{probe}*）")
    # METADATA：版本一致 + 基础依赖钉版一致 + 无跨包依赖
    md = _read_text(artifact, "METADATA")
    if f"Version: {ver}" not in md:
        errors.append(f"METADATA 版本与 {ver} 不一致")
    pins = {}
    for line in md.splitlines():
        if line.startswith("Requires-Dist:") and "extra ==" not in line:
            req = line[len("Requires-Dist:"):].strip()
            name, _, v = req.partition("==")
            pins[name.strip().lower()] = v.strip()
    base = base_dependency_pins()
    for k, v in base.items():
        if pins.get(k) != v:
            errors.append(f"基础依赖 {k} 钉版不一致：pyproject={v} metadata={pins.get(k)}")
    extra_base = sorted(set(pins) - set(base))
    if extra_base:
        errors.append(f"METADATA 多出非基础依赖：{', '.join(extra_base)}")
    ep = _entry_points(artifact)
    flat = ep.replace(" ", "")
    if "xccv=xccv.cli:main" not in flat:
        errors.append("entry_points 缺 xccv = xccv.cli:main")
    if "xccv-engine=xccv.engine.cli:main" not in flat:
        errors.append("entry_points 缺 xccv-engine = xccv.engine.cli:main")
    if errors:
        _fail(errors, f"wheel {artifact.name}（{len(names)} 成员）")
    else:
        print(f"[OK] wheel {artifact.name}（{len(names)} 成员，引擎随包，"
              f"依赖=基础钉版）")
    return not errors


def check_sdist(artifact: Path, ver: str) -> bool:
    errors: list[str] = []
    names = _members(artifact)
    prefix = f"xccv-{ver}/"
    rel_names = set()
    for n in names:
        rel_names.add(n.removeprefix(prefix))
    for req in ("pyproject.toml", "xccv/__init__.py", "xccv/cli.py",
                "xccv/engine/__init__.py", "requirements.txt", "README.md"):
        if req not in rel_names:
            errors.append(f"sdist 缺 {req}")
    if not any(r.startswith("xccv/webapp/locales/") for r in rel_names):
        errors.append("sdist 缺 xccv/webapp/locales（wheel 复构建需要）")
    if not any(r.startswith("xccv/engine/") and r.endswith(".py") for r in rel_names):
        errors.append("sdist 缺引擎源码")
    for r in rel_names:
        if "__pycache__" in r or r.endswith(".pyc"):
            errors.append(f"缓存混入：{r}")
        if r.startswith("xccv/engine/weights/") and not r.endswith(".py"):
            errors.append(f"权重二进制混入：{r}")
        if any(r.startswith(d) for d in WEBAPP_JUNK_DIRS):
            errors.append(f"前端构建树混入：{r}")
        if "/testdata/" in r:
            errors.append(f"测试数据混入：{r}")
        junk = _junk_member(r)
        if junk:
            errors.append(f"{junk}混入：{r}")
    try:
        pkg_info = _read_text(artifact, "PKG-INFO")
        if f"Version: {ver}" not in pkg_info:
            errors.append(f"PKG-INFO 版本与 {ver} 不一致")
    except KeyError:
        errors.append("sdist 缺 PKG-INFO")
    if errors:
        _fail(errors, f"sdist {artifact.name}（{len(names)} 成员）")
    else:
        print(f"[OK] sdist {artifact.name}（{len(names)} 成员）")
    return not errors


def main(argv: list[str]) -> int:
    args = argv[1:]
    artifacts = [Path(a) for a in args] if args else sorted(
        (ROOT / "dist").glob("*")) if (ROOT / "dist").is_dir() else []
    if not artifacts:
        print("没有待检查产物（dist/ 为空）——先运行 python tools/build_wheels.py")
        return 2
    ver = package_version()
    ok = True
    for artifact in artifacts:
        if artifact.name.endswith(".whl"):
            ok &= check_wheel(artifact, ver)
        elif artifact.name.endswith(".tar.gz"):
            ok &= check_sdist(artifact, ver)
        else:
            print(f"[SKIP] {artifact.name}")
    print("wheel/sdist 内容断言：" + ("全绿" if ok else "存在违规"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
