//! Platform table and argument handling: which window a shell process hosts.

use std::path::{Path, PathBuf};

/// The page a platform window shows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Page {
    /// The bundled app page; the bridge host is `xccv.bridge.ws_server`.
    App,
    /// The legacy LiteGraph flow editor, served from the bundled page tree.
    FlowCanvas,
    /// The defect synthesis workbench, served by a local web service on a
    /// loopback port; no bridge host is involved.
    DefectGen,
}

/// One hostable platform: window geometry, initial title and page route.
#[derive(Clone, Copy)]
pub struct PlatformSpec {
    pub key: &'static str,
    pub title_zh: &'static str,
    pub title_en: &'static str,
    /// Query string appended to the page entry (`index.html?<query>`).
    pub query: &'static str,
    pub width: f64,
    pub height: f64,
    /// Zero means no lower bound.
    pub min_width: f64,
    pub min_height: f64,
    /// The platform keeps no per-platform log file.
    pub no_log: bool,
    pub page: Page,
    /// Window icon (PNG), shown by the task switcher.
    pub icon: &'static [u8],
}

const ICON_APP: &[u8] = include_bytes!("../icons/platform/app.png");
const ICON_DEPLOY: &[u8] = include_bytes!("../icons/platform/deploy.png");
const ICON_MODEL_LOAD: &[u8] = include_bytes!("../icons/platform/model_load.png");
const ICON_CSHARP: &[u8] = include_bytes!("../icons/platform/csharp_demo.png");
const ICON_FLOW: &[u8] = include_bytes!("../icons/platform/flow.png");
const ICON_ANNOTATION: &[u8] = include_bytes!("../icons/platform/annotation.png");
const ICON_TRAINING: &[u8] = include_bytes!("../icons/platform/training.png");
const ICON_TESTING: &[u8] = include_bytes!("../icons/platform/testing.png");
const ICON_TOOLS: &[u8] = include_bytes!("../icons/platform/tools.png");
const ICON_DEFECTGEN: &[u8] = include_bytes!("../icons/platform/defectgen.png");

pub const PLATFORMS: &[PlatformSpec] = &[
    PlatformSpec {
        key: "main",
        title_zh: "XC视觉多功能平台",
        title_en: "XCcv Multi-functional Platform",
        query: "route=",
        width: 1280.0,
        height: 780.0,
        min_width: 1100.0,
        min_height: 680.0,
        no_log: false,
        page: Page::App,
        icon: ICON_APP,
    },
    PlatformSpec {
        key: "deploy",
        title_zh: "XCcv 推理服务",
        title_en: "XCcv Inference Service",
        query: "route=deploy&view=service",
        width: 1080.0,
        height: 720.0,
        min_width: 900.0,
        min_height: 600.0,
        no_log: false,
        page: Page::App,
        icon: ICON_DEPLOY,
    },
    PlatformSpec {
        key: "model_load",
        title_zh: "XCcv 模型加载",
        title_en: "XCcv Model Loading",
        query: "route=deploy&view=models",
        width: 980.0,
        height: 640.0,
        min_width: 820.0,
        min_height: 540.0,
        no_log: false,
        page: Page::App,
        icon: ICON_MODEL_LOAD,
    },
    PlatformSpec {
        key: "csharp_test",
        title_zh: "XCcv C# 测试",
        title_en: "XCcv C# Test",
        query: "route=deploy&view=csharp",
        width: 760.0,
        height: 520.0,
        min_width: 640.0,
        min_height: 440.0,
        no_log: false,
        page: Page::App,
        icon: ICON_CSHARP,
    },
    PlatformSpec {
        key: "annotation",
        title_zh: "标注平台",
        title_en: "Annotation",
        query: "route=annotate",
        width: 1520.0,
        height: 940.0,
        min_width: 1100.0,
        min_height: 680.0,
        no_log: true,
        page: Page::App,
        icon: ICON_ANNOTATION,
    },
    PlatformSpec {
        key: "training",
        title_zh: "XCcv 训练平台",
        title_en: "XCcv Training Platform",
        query: "route=training",
        width: 1520.0,
        height: 940.0,
        min_width: 1100.0,
        min_height: 680.0,
        no_log: false,
        page: Page::App,
        icon: ICON_TRAINING,
    },
    PlatformSpec {
        key: "testing",
        title_zh: "XCcv 测试平台",
        title_en: "XCcv Testing Platform",
        query: "route=testing",
        width: 1520.0,
        height: 940.0,
        min_width: 1100.0,
        min_height: 680.0,
        no_log: false,
        page: Page::App,
        icon: ICON_TESTING,
    },
    PlatformSpec {
        key: "tools",
        title_zh: "XCcv 模型工具",
        title_en: "XCcv Model Tools",
        query: "route=tools",
        width: 1180.0,
        height: 540.0,
        min_width: 980.0,
        min_height: 480.0,
        no_log: false,
        page: Page::App,
        icon: ICON_TOOLS,
    },
    PlatformSpec {
        key: "flow",
        title_zh: "流程图编辑器 - XCcv 流程图",
        title_en: "Flow Editor - XCcv Flow",
        query: "",
        width: 1240.0,
        height: 800.0,
        min_width: 900.0,
        min_height: 600.0,
        no_log: false,
        page: Page::FlowCanvas,
        icon: ICON_FLOW,
    },
    PlatformSpec {
        key: "defectgen",
        title_zh: "缺陷生成  -  XCcv DefectAugmentStudio",
        title_en: "Defect Generation  -  XCcv DefectAugmentStudio",
        query: "",
        width: 1360.0,
        height: 860.0,
        min_width: 0.0,
        min_height: 0.0,
        no_log: true,
        page: Page::DefectGen,
        icon: ICON_DEFECTGEN,
    },
];

pub fn find(key: &str) -> Option<&'static PlatformSpec> {
    PLATFORMS.iter().find(|p| p.key == key)
}

/// Tauri application identifier of a platform (underscores are not used in
/// bundle identifiers, so deployment keys are mapped to readable segments).
pub fn identifier(key: &str) -> String {
    match key {
        "model_load" => "com.xccv.platform.modelload".into(),
        "csharp_test" => "com.xccv.platform.csharptest".into(),
        other => format!("com.xccv.platform.{other}"),
    }
}

/// Executable name of one platform (each platform ships its own binary).
/// The main platform keeps the product name `XCcv`; others carry the
/// platform key in the file name so task manager entries stay distinguishable.
pub fn exe_name(key: &str) -> String {
    let base = match key {
        "main" => "XCcv",
        "deploy" => "XCcvDeploy",
        "model_load" => "XCcvModelLoad",
        "csharp_test" => "XCcvCSharp",
        "flow" => "XCcvFlow",
        "annotation" => "XCcvAnnotation",
        "training" => "XCcvTraining",
        "testing" => "XCcvTesting",
        "tools" => "XCcvTools",
        "defectgen" => "XCcvDefectGen",
        _ => return String::new(),
    };
    if cfg!(windows) {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

/// Parsed command line: platform spec, business arguments, selftest flag.
pub struct Launch {
    pub spec: &'static PlatformSpec,
    pub args: Vec<String>,
    pub selftest: bool,
}

/// Parse this executable's arguments. The executable itself determines the
/// platform; a leading legacy key argument equal to the platform key is
/// tolerated and dropped so old invocations keep working.
pub fn parse_args(platform_key: &'static str, argv: &[String]) -> Launch {
    let selftest = argv.iter().skip(1).any(|a| a == "--selftest");
    let mut rest: Vec<String> = argv.iter().skip(1)
        .filter(|a| !a.starts_with("--"))
        .cloned()
        .collect();
    if rest.first().map(|a| a == platform_key).unwrap_or(false) {
        rest.remove(0);
    }
    let spec = find(platform_key).unwrap_or_else(|| find("main").unwrap());
    Launch { spec, args: rest, selftest }
}

/// Business arguments of a forwarded second-instance command line.
pub fn business_args(argv: &[String], key: &str) -> Vec<String> {
    let mut out: Vec<String> = argv.iter().skip(1)
        .filter(|a| !a.starts_with("--"))
        .cloned()
        .collect();
    if out.first().map(|a| a == key).unwrap_or(false) {
        out.remove(0);
    }
    out
}

/// Application root: nearest ancestor holding the Python package or the
/// interpreter pointer (development tree or installed layout alike).
pub fn find_app_root() -> PathBuf {
    let mut cur = std::env::current_exe().ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    while let Some(dir) = cur {
        if dir.join("python_path.txt").is_file()
            || dir.join("xccv").join("__init__.py").is_file()
        {
            return dir;
        }
        cur = dir.parent().map(Path::to_path_buf);
    }
    // Development fallback: the crate lives at <root>/xccv/webapp/src-tauri.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent().and_then(Path::parent).and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Shared UI language preference (`platform_data/ui_lang.json`).
pub fn read_lang(app_root: &Path) -> String {
    std::fs::read_to_string(app_root.join("platform_data").join("ui_lang.json"))
        .map(|text| if text.contains("\"en\"") { "en".to_string() } else { "zh".to_string() })
        .unwrap_or_else(|_| "zh".to_string())
}

impl PlatformSpec {
    /// Initial window title for the shared UI language.
    pub fn title(&self, lang: &str) -> &'static str {
        if lang == "en" { self.title_en } else { self.title_zh }
    }
}
