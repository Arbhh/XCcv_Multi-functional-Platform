"""文档发布对账工具：README/SECURITY 对外口径 vs 代码事实。

- 算子数：流程引擎内置 ops 子模块 @register_node 装饰类数（AST 静态解析，
  不 import 模型/引擎层——纯文档改动也无需安装 torch 即可对账）；
- 节点数：内置 ops + 旧链兼容委托节点的总和（前端画布展示口径）；
- 模型数：models/catalog.py 的 MODEL_CATALOG 字面量键数（模型清单的
  单一事实源；registry 在其上挂创建工厂）；
- SECURITY.md 支持版本表须含当前支持线（0.8.x）；
- 版本矩阵：torch/torchvision 安装口径在 README（中英）/ requirements.txt
  注释 / ci.yml 三方一致（requirements.txt 本身不含 torch——对账的是
  "口径一致"：三处出现的版本号与安装源必须相同，而非字面相同）。

用法：python tools/doc_reconcile.py [--root 仓库根]
缺省 root = 本脚本所在仓库根。口径不符退出码 1，
并打印应写入的数字（人工/脚本按输出修正文档后重跑应全绿）。
"""
import argparse
import ast
import json
import re
from pathlib import Path

BUILTIN_OPS_MODULES = ("ai_bridge", "crop", "det_filters", "external_ops",
                       "listops", "locate", "logic", "measure", "output",
                       "preprocess", "source")
CURRENT_SUPPORT_LINE = "0.8.x"

# 版本矩阵内置基准（单一真相源为 tools/versions.json；临时仓库夹具等
# 缺失场景回退此表——真实仓库缺失时由 check_dependency_matrix 报错）
DEFAULT_VERSIONS = {
    "python": "3.11",
    "torch": "2.7.1",
    "torchvision": "0.22.1",
    "ultralytics": "8.4.7",
    "ultralytics_torch_upper": "2.10",
    "torch_index_cpu": "https://download.pytorch.org/whl/cpu",
    "torch_index_cu126": "https://download.pytorch.org/whl/cu126",
    "torch_index_cu128": "https://download.pytorch.org/whl/cu128",
}


def load_versions(root: Path) -> dict:
    """读版本矩阵单一真相源（tools/versions.json）；缺失回退内置基准。"""
    path = root / "tools" / "versions.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise SystemExit(f"版本矩阵文件损坏: {path}（{e}）")
    return dict(DEFAULT_VERSIONS)


def _count_registered(path: Path) -> int:
    """文件内 @register_node 装饰类数（AST 静态）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    n = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for dec in node.decorator_list:
            name = dec.id if isinstance(dec, ast.Name) else (
                dec.attr if isinstance(dec, ast.Attribute) else "")
            if name == "register_node":
                n += 1
                break
    return n


def builtin_ops_count(root: Path) -> int:
    return sum(_count_registered(root / "xccv" / "engine" / "flow" / "ops"
                                 / f"{m}.py") for m in BUILTIN_OPS_MODULES)


def all_nodes_count(root: Path) -> int:
    """内置 ops + 旧链兼容委托节点（前端节点库总数）。"""
    return builtin_ops_count(root) + _count_registered(
        root / "xccv" / "engine" / "flow" / "legacy_adapter.py")


def builtin_models_count(root: Path) -> int:
    """MODEL_CATALOG 字面量键数（AST 静态）。

    模型清单的单一事实源在 models/catalog.py（零 torch）；registry 在
    目录之上挂创建工厂，不另存名称表。
    """
    path = root / "xccv" / "engine" / "models" / "catalog.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) \
                and getattr(node.target, "id", "") == "MODEL_CATALOG" \
                and isinstance(node.value, ast.Dict):
            return len(node.value.keys)
    raise RuntimeError("MODEL_CATALOG 字典字面量未找到")


def check_dependency_matrix(root: Path, problems: list) -> None:
    """版本矩阵五处并列对账（单一真相源 tools/versions.json）。

    双组拆分口径：requirements.txt = 壳层组（零 ML，不得出现
    torch/ultralytics 等安装行）；torch/torchvision 安装口径随引擎组
    （requirements-engine.txt 注释）与 ci.yml / README 中英 /
    tools/setup_env.py 五处对 versions.json 一致，漂移即失败。
    """
    versions = load_versions(root)
    torch_v = versions["torch"]
    tv_v = versions["torchvision"]
    upper = str(versions.get("ultralytics_torch_upper", "2.10"))
    cpu_url = versions["torch_index_cpu"]

    vpath = root / "tools" / "versions.json"
    has_versions_json = vpath.is_file()

    ci = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    m = re.search(r'torch==([\w.]+)"\s+"torchvision==([\w.]+)"', ci)
    if m is None:
        problems.append("ci.yml 未找到 torch/torchvision 固定版本安装行")
        return
    ci_torch, ci_tv = m.group(1), m.group(2)
    if ci_torch != torch_v or ci_tv != tv_v:
        problems.append(f"ci.yml 版本 {ci_torch}/{ci_tv} ≠ 基准 "
                        f"{torch_v}/{tv_v}")
    if cpu_url not in ci:
        problems.append(f"ci.yml 缺 CPU 源 {cpu_url}")
    if f"torch<{upper}" not in ci:
        problems.append(f"ci.yml 缺 ultralytics 上界约束说明（torch<{upper}）")

    for name in ("README.md", "README_EN.md"):
        text = (root / name).read_text(encoding="utf-8")
        if f"torch=={torch_v}" not in text:
            problems.append(f"{name} 缺 torch=={torch_v} 固定版本")
        if f"torchvision=={tv_v}" not in text:
            problems.append(f"{name} 缺 torchvision=={tv_v} 固定版本")
        if versions["torch_index_cu128"] not in text:
            problems.append(f"{name} 缺本地 cu128 源示例")
        # 双语关键字段：CI 用 CPU 源 / 本地按显卡选源（中英文各留锚点词）
        if cpu_url not in text:
            problems.append(f"{name} 缺 CPU 源说明")
        if f"torch<{upper}" not in text:
            problems.append(f"{name} 缺 ultralytics 上界约束说明（torch<{upper}）")

    # 壳层组（requirements.txt）：零 ML——torch 全家与 ML 依赖只在引擎组
    req = (root / "requirements.txt").read_text(encoding="utf-8")
    if re.search(r"(?m)^\s*(torch|torchvision)\s*[=<>~!]", req):
        problems.append("requirements.txt 壳层组不应包含 torch/torchvision "
                        "安装行（ML 全家在 requirements-engine.txt）")
    for pkg in ("ultralytics", "onnxruntime", "torch-pruning", "timm",
                "anomalib", "transformers", "scikit-learn", "scikit-image"):
        if re.search(rf"(?m)^\s*{re.escape(pkg)}\s*[=<>~!]", req):
            problems.append(f"requirements.txt 壳层组不应包含 {pkg}"
                            "（ML 依赖在 requirements-engine.txt）")

    # 引擎组：torch/torchvision 安装口径注释
    eng_name = str(versions.get("requirements_engine", "")
                   or "requirements-engine.txt")
    eng_path = root / eng_name
    if eng_path.is_file():
        eng = eng_path.read_text(encoding="utf-8")
        if f"torch=={torch_v}" not in eng:
            problems.append(f"{eng_name} 注释缺 torch=={torch_v} 口径")
        if f"torchvision=={tv_v}" not in eng:
            problems.append(f"{eng_name} 注释缺 torchvision=={tv_v} 口径")
    else:
        problems.append(f"缺引擎依赖组 {eng_name}（双 venv 拆分）")

    setup = root / "tools" / "setup_env.py"
    if setup.is_file():
        stext = setup.read_text(encoding="utf-8")
        if "versions.json" not in stext:
            problems.append("tools/setup_env.py 未接入 versions.json"
                            "（应作为单一真相源读取）")
        elif torch_v not in stext:
            problems.append(f"tools/setup_env.py 未见 torch=={torch_v} 口径"
                            "（注释或默认参数需与矩阵一致）")

    cons = root / "constraints.txt"
    if cons.is_file():
        ctext = cons.read_text(encoding="utf-8")
        if f"torch=={torch_v}" not in ctext \
                or f"torchvision=={tv_v}" not in ctext:
            problems.append(f"constraints.txt 未固化 "
                            f"torch=={torch_v}/torchvision=={tv_v}")


def check_result_schema(root: Path, problems: list) -> None:
    """result_schema.md 顶层字段表对账：代码事实键必须出现在文档。

    对账对象 = 统一检出 JSON 的顶层契约键（result_json.py 单一实现）；
    代码侧有、文档侧缺 → 文档漏字段（只增不改规则下的漂移）即报。
    """
    code = (root / "xccv" / "engine" / "result_json.py").read_text(encoding="utf-8")
    doc = (root / "docs" / "result_schema.md").read_text(encoding="utf-8")
    for key in ("schema_version", "task", "source", "model", "inference",
                "detections", "classifications", "geometries", "measurements",
                "verdict", "score_semantics"):
        in_code = re.search(rf'"{key}":', code) is not None
        in_doc = re.search(rf'"{key}"', doc) is not None
        if in_code and not in_doc:
            problems.append(f"docs/result_schema.md 缺顶层契约键 \"{key}\""
                            "（result_json.py 已产出——只增不改规则要求文档同步）")


def check_job_protocol(root: Path, problems: list) -> None:
    """任务运行协议 v1 文档与 worker 实现一致性。

    docs/job_protocol_v1.md 声明 protocol_version: 1；两个 worker 源码
    必须真实 emit hello（含 protocol_version=1）；train_worker 还须发
    标准字段 done（ok/message/metrics）。
    """
    doc = root / "docs" / "job_protocol_v1.md"
    if not doc.is_file():
        problems.append("缺 docs/job_protocol_v1.md（任务运行协议规范）")
        return
    if "protocol_version" not in doc.read_text(encoding="utf-8"):
        problems.append("job_protocol_v1.md 未声明 protocol_version")
    tw = (root / "xccv" / "training" / "train_worker.py")
    pw = (root / "xccv" / "engine" / "prune_worker.py")
    for path in (tw, pw):
        text = path.read_text(encoding="utf-8")
        if '"hello"' not in text or "protocol_version" not in text:
            problems.append(f"{path.name} 未发 hello 握手（协议 v1 对齐缺失）")
        # done 标准字段：字符串键 "metrics" 或 emit 关键字 metrics= 皆可
        if '"metrics"' not in text and "metrics=" not in text:
            problems.append(f"{path.name} done 未用标准 metrics 字段（v1）")


def check_dual_venv(root: Path, problems: list) -> None:
    """双 venv 拆分对账：引擎依赖组/解释器提示文件/setup_env 接线。"""
    versions = load_versions(root)
    req_engine = versions.get("requirements_engine", "")
    if not req_engine:
        problems.append("versions.json 缺 requirements_engine 键（双 venv 拆分）")
        return
    path = root / req_engine
    if not path.is_file():
        problems.append(f"缺引擎依赖组 {req_engine}（setup_env --engine-dir 安装源）")
        return
    text = path.read_text(encoding="utf-8")
    ul = versions.get("ultralytics", "")
    if ul and f"ultralytics=={ul}" not in text:
        problems.append(f"{req_engine} ultralytics 版本 ≠ versions.json（{ul}）")
    if "torch-pruning" not in text:
        problems.append(f"{req_engine} 缺 torch-pruning（剪枝子进程依赖）")
    if "psutil" not in text:
        problems.append(f"{req_engine} 缺 psutil（任务托管水位看门狗）")
    if not re.search(r"^openvino==", text, re.M):
        problems.append(f"{req_engine} 缺 openvino（加速导出子进程依赖，须为生效行）")
    if not re.search(r"^onnx==", text, re.M):
        problems.append(f"{req_engine} 缺 onnx（TensorRT 导出的 ONNX 中间产物依赖）")
    setup_env = (root / "tools" / "setup_env.py").read_text(encoding="utf-8")
    if "--engine-dir" not in setup_env:
        problems.append("setup_env.py 未接 --engine-dir（引擎环境安装入口）")
    if "python_engine_path.txt" not in setup_env:
        problems.append("setup_env.py 未写 python_engine_path.txt（引擎解释器提示）")
    # 壳层去 torch 接线对账
    if 'default="venv-shell"' not in setup_env:
        problems.append("setup_env.py 壳层 venv 缺省名应为 venv-shell")
    if "with_torch=False" not in setup_env:
        problems.append("setup_env.py 壳层安装终验应为无 torch 导入链"
                        "（verify_runtime_chain with_torch=False）")
    deploy = (root / "xccv" / "deploy_platform.py").read_text(encoding="utf-8")
    if "engine_python()" not in deploy or "importlib.import_module('xccv.service.main')" not in deploy:
        problems.append("deploy_platform.py 推理服务子进程应经引擎解释器拉起"
                        "（engine_python()）")
    app_paths = (root / "xccv" / "app_paths.py").read_text(encoding="utf-8")
    if "def engine_python" not in app_paths:
        problems.append("app_paths.py 缺 engine_python()（jobs 解释器解析）")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()
    root = Path(args.root)

    ops_n = builtin_ops_count(root)
    nodes_n = all_nodes_count(root)
    models_n = builtin_models_count(root)
    print(f"代码事实：内置算子 {ops_n} 个；画布节点 {nodes_n} 个；内置模型 {models_n} 种")

    problems = []

    readme = (root / "README.md").read_text(encoding="utf-8")
    for m in re.finditer(r"(\d+)\s*个\s*AI 与通用算子", readme):
        if int(m.group(1)) != ops_n:
            problems.append(f"README.md 算子数 {m.group(1)} ≠ {ops_n}")
    for m in re.finditer(r"(\d+)\s*个节点", readme):
        if int(m.group(1)) != nodes_n:
            problems.append(f"README.md 节点数 {m.group(1)} ≠ {nodes_n}")
    for m in re.finditer(r"(\d+)\s*种内置模型", readme):
        if int(m.group(1)) != models_n:
            problems.append(f"README.md 模型数 {m.group(1)} ≠ {models_n}")

    readme_en = (root / "README_EN.md").read_text(encoding="utf-8")
    for m in re.finditer(r"(\d+)\s*AI & common operators", readme_en):
        if int(m.group(1)) != ops_n:
            problems.append(f"README_EN.md operators {m.group(1)} ≠ {ops_n}")
    for m in re.finditer(r"(\d+)\s*built-in models", readme_en):
        if int(m.group(1)) != models_n:
            problems.append(f"README_EN.md models {m.group(1)} ≠ {models_n}")
    for m in re.finditer(r"\((\d+) nodes", readme_en):
        if int(m.group(1)) != nodes_n:
            problems.append(f"README_EN.md nodes {m.group(1)} ≠ {nodes_n}")

    sec = (root / "SECURITY.md").read_text(encoding="utf-8")
    if CURRENT_SUPPORT_LINE not in sec:
        problems.append(f"SECURITY.md 缺当前支持线 {CURRENT_SUPPORT_LINE}")

    check_dependency_matrix(root, problems)
    check_result_schema(root, problems)
    check_job_protocol(root, problems)
    check_dual_venv(root, problems)

    versions = load_versions(root)
    if not (root / "tools" / "versions.json").is_file():
        problems.append("缺单一真相源 tools/versions.json"
                        "（ci/setup_env/requirements/README 五处口径的唯一基准）")
    if not (root / "constraints.txt").is_file():
        problems.append("缺 constraints.txt（实测组合固化，安装命令 -c 引用）")

    if problems:
        print("口径漂移（请修文档至下述事实后重跑）：")
        for p in problems:
            print("  -", p)
        return 1
    print(f"对账全绿：README/README_EN/SECURITY 与代码事实一致；"
          f"版本矩阵（tools/versions.json 单一真相源）"
          f"torch=={versions['torch']} / torchvision=={versions['torchvision']}，"
          f"ci.yml / requirements.txt / README 中英 / setup_env 五处并列一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
