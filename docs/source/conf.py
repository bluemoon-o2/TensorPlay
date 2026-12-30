# TensorPlay documentation build configuration file.

import functools
import importlib
import inspect
import os
from pathlib import Path
import re
import sys

# -- Path setup ------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _is_repo_root_entry(entry: str) -> bool:
    try:
        path = Path.cwd() if entry == "" else Path(entry)
        return path.resolve() == _REPO_ROOT
    except OSError:
        return False


# Prefer a built/installed tensorplay over the in-repo Python sources: the
# package dir here has no version.py or compiled _C, so importing it directly
# fails without a source build. Strip any repo-root entry (including "" when
# sphinx-build is invoked from the repo root) before trying to import, and
# only fall back to the repo root when nothing is installed (e.g. an in-place
# source build).
_orig_sys_path = list(sys.path)
sys.path[:] = [p for p in _orig_sys_path if not _is_repo_root_entry(p)]
try:
    import tensorplay  # noqa: E402,F401
except ModuleNotFoundError as _exc:
    if _exc.name != "tensorplay":
        raise
    sys.path[:] = _orig_sys_path
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    import tensorplay  # noqa: E402,F401

# The API prose docstrings are attached lazily by this module; autodoc reads
# __doc__ attributes during the build, so the attachments must run first.
import tensorplay._docs  # noqa: E402,F401

# -- Project information -----------------------------------------------------

project = "TensorPlay"
copyright = "2025, zlx"
author = "TensorPlay contributors"
release = getattr(tensorplay, "__version__", "main")

version = release

# -- GitHub source link configuration (sphinx.ext.linkcode) ------------------

_GITHUB_REPO_URL = "https://github.com/bluemoon-o2/TensorPlay"
_TENSORPLAY_PKG_DIR = Path(tensorplay.__file__).resolve().parent
# Build-generated files that exist inside installed wheels but are not tracked
# in the Git repository.
_GENERATED_REPO_FILES = frozenset({"tensorplay/version.py"})


def _github_source_ref() -> str:
    """Resolve the Git ref (tag, commit SHA, or 'main') for linkcode URLs."""
    for env_var in ("DOCS_GITHUB_REF", "RELEASE_TAG"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    if os.environ.get("GITHUB_REF_TYPE") == "tag":
        tag = os.environ.get("GITHUB_REF_NAME", "").strip()
        if tag:
            return tag
    sha = os.environ.get("GITHUB_SHA", "").strip()
    if sha:
        return sha
    return "main"


_GITHUB_SOURCE_REF = _github_source_ref()


def _unwrap_object(obj):
    """Unwrap properties, descriptors, partials, and decorated callables."""
    seen: set[int] = set()
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        if isinstance(obj, property):
            inner = obj.fget or obj.fset or obj.fdel
            if inner is None:
                return None
            obj = inner
        elif isinstance(obj, functools.cached_property):
            obj = obj.func
        elif isinstance(obj, functools.partial):
            obj = obj.func
        elif isinstance(obj, (classmethod, staticmethod)):
            obj = obj.__func__
        else:
            try:
                unwrapped = inspect.unwrap(obj)
            except Exception:
                break
            if unwrapped is obj:
                break
            obj = unwrapped
    return obj


def _resolve_python_object(modname: str, fullname: str):
    """Resolve (module, fullname) to a Python object without raising."""
    mod = sys.modules.get(modname)
    if mod is None:
        try:
            mod = importlib.import_module(modname)
        except Exception:
            return None

    candidates = [fullname]
    prefix = f"{modname}."
    if fullname.startswith(prefix):
        candidates.append(fullname[len(prefix) :])

    for attr_path in candidates:
        obj = mod
        ok = True
        for part in attr_path.split("."):
            if not part:
                ok = False
                break
            try:
                obj = getattr(obj, part)
            except Exception:
                ok = False
                break
        if ok:
            return obj
    return None


def _to_repo_relative_path(source_file: str) -> Path | None:
    """Map an inspect source path (installed wheel or source tree) to a repo path."""
    try:
        resolved = Path(source_file).resolve()
    except Exception:
        return None

    rel: Path | None = None
    try:
        rel = Path("tensorplay") / resolved.relative_to(_TENSORPLAY_PKG_DIR)
    except ValueError:
        try:
            rel = resolved.relative_to(_REPO_ROOT)
        except ValueError:
            return None

    rel_posix = rel.as_posix()
    if rel_posix in _GENERATED_REPO_FILES:
        return None
    if not (_REPO_ROOT / rel).is_file():
        return None
    return rel


def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
    """Map Python symbols to exact GitHub source lines for sphinx.ext.linkcode."""
    if domain != "py":
        return None

    modname = info.get("module")
    fullname = info.get("fullname")
    if not modname or not fullname:
        return None

    obj = _resolve_python_object(modname, fullname)
    obj = _unwrap_object(obj)
    if obj is None:
        return None

    # Require both getsourcefile and getsourcelines to succeed. C++ pybind11
    # extension types (e.g., TensorBase, dtype, device) can report the package
    # __init__.py via getsourcefile while failing getsourcelines with OSError.
    try:
        source_file = inspect.getsourcefile(obj)
        if not source_file:
            return None
        source_lines, lineno = inspect.getsourcelines(obj)
    except Exception:
        return None

    rel = _to_repo_relative_path(source_file)
    if rel is None:
        return None

    if not source_lines:
        return None

    start = 1 if lineno <= 0 else lineno
    end = start + len(source_lines) - 1
    return f"{_GITHUB_REPO_URL}/blob/{_GITHUB_SOURCE_REF}/{rel.as_posix()}#L{start}-L{end}"


# -- General configuration ----------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.todo",
    "sphinx.ext.coverage",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.linkcode",
    "sphinx_copybutton",
    "myst_parser",
]

templates_path = ["_templates"]
# autosummary writes .rst stubs into source/generated, so both suffixes must
# be registered even though all handwritten pages are MyST markdown.
source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}
exclude_patterns = []
master_doc = "index"

# MyST options used by this documentation build.
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
]
# dollarmath's default delimiter matching treats any pair of `$` as an equation,
# which swallows literal shell variables in prose. Requiring the delimiters to
# sit flush against the content keeps those as text while real formulas render.
myst_dmath_allow_space = False
myst_heading_anchors = 4

# autodoc / autosummary options
autosummary_generate = True
numpydoc_show_class_members = False
# Render docstring "Attributes:" blocks as :ivar: fields instead of object
# descriptions; emitting a second py:attribute per field duplicates what
# autodoc already documents for the same members.
napoleon_use_ivar = True

# autosectionlabel throws warnings if section names are duplicated.
# Do not throw a warning for duplicated section names in different documents.
autosectionlabel_prefix_document = True

# Disable docstring inheritance.
autodoc_inherit_docstrings = False

# Doctest defaults for `sphinx-build -b doctest`.
doctest_global_setup = """
import tensorplay
import tensorplay as tp
"""

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

# If true, `todo` and `todoList` produce output, else they produce nothing.
todo_include_todos = False

# -- Options for HTML output ---------------------------------------------------

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_title = f"{project} documentation"

# Performance & output hygiene:
# - Collapsing the sidebar and capping depth at 2 avoids rendering all ~2,550
#   generated autosummary stubs into every HTML page's <nav> (a major O(N^2)
#   Sphinx/BeautifulSoup bottleneck in sphinx_book_theme).
# - Disabling html_copy_source skips copying thousands of generated .rst stubs
#   into _sources/, which neither the website generator nor linkcode uses.
html_copy_source = False
html_show_sourcelink = False
html_theme_options = {
    "collapse_navbar": True,
    "max_navbar_depth": 2,
    "repository_url": _GITHUB_REPO_URL,
    "path_to_docs": "docs/source",
    "use_repository_button": True,
}

# -- Intersphinx -----------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

# -- Linkcheck configuration -----------------------------------------------------

linkcheck_timeout = 15
linkcheck_retries = 2
linkcheck_workers = 8
linkcheck_rate_limit_timeout = 30
user_agent = "TensorPlay-Docs-Linkcheck/1.0 (+https://github.com/bluemoon-o2/TensorPlay)"
# GitHub and SPA docs render fragment anchors client-side.
linkcheck_anchors_ignore_for_url = [
    r"^https://github\.com/",
    r"^https://www\.tensorplay\.cn/",
]
# Ignore local/example placeholders and bot-blocking / paywalled third-party
# domains that routinely return 403/429 to CI runners.
linkcheck_ignore = [
    r"^https?://localhost(?::\d+)?(?:/.*)?$",
    r"^https?://127\.0\.0\.1(?::\d+)?(?:/.*)?$",
    r"^https?://0\.0\.0\.0(?::\d+)?(?:/.*)?$",
    r"^https?://worker-host(?::\w+)?(?:/.*)?$",
    r"^https?://<[^>]+>.*$",
    r"^https?://example\.com(?:/.*)?$",
    r"^https?://(?:developer|docs)\.nvidia\.com/.*",
    r"^https?://doi\.org/.*",
    r"^https?://dl\.acm\.org/.*",
    r"^https?://ieeexplore\.ieee\.org/.*",
    r"^https?://(?:www\.)?sciencedirect\.com/.*",
    r"^https?://link\.springer\.com/.*",
    r"^https?://paperswithcode\.com/.*",
    r"^https?://colab\.research\.google\.com/.*",
    r"^https?://ui\.perfetto\.dev/.*",
    r"^https?://download\.tensorplay\.cn/.*",
    r"^https?://nhigham\.com/.*",
]

# -- Nitpick and warnings ----------------------------------------------------------

# Default builds keep nitpicky off because C++ _C builtins and third-party type
# names appear throughout signatures; enable strict cross-reference checking via
# `SPHINX_NITPICKY=1 make -C docs html` or `make -C docs nitpick`.
nitpicky = os.environ.get("SPHINX_NITPICKY", "").strip().lower() in {"1", "true", "yes"}

nitpick_ignore_regex = [
    (r"py:.*", r"^tensorplay\._C\..*"),
    (r"py:class", r"^(?:Tensor|optional|callable|ndarray|numpy\..*)$"),
    (r"py:class", r"^(?:typing\..*|collections\.abc\..*|pathlib\.Path|os\.PathLike)$"),
    (r"py:class", r"^(?:_?T|T_co|Self|Device|DType|Size|Layout|MemoryFormat)$"),
]

_SIGNATURE_ONLY = re.compile(r"^\s*[\w.]+\([^()]*\)\s*->", re.S)

_STDLIB_BYTE_CONVERSION = (
    "Return the integer represented by the given array of bytes.",
    "Return an array of bytes representing an integer.",
)

_MASKED_OPS_WRAPPER = re.compile(r"^Masking-aware application of \S+ to this MaskedTensor\.$")


def _strip_reference_assets(app, what, name, obj, options, lines):
    # Safety net for older wheels: generated assets under
    # docs/source/scripts/*_images are not shipped in this repository.
    lines[:] = [
        line for line in lines
        if not re.match(r"^\s*\.\.\s+image::\s+\S*(?:scripts/|_images/)", line)
    ]
    # Enum helpers re-export the built-in int conversions; their inherited
    # prose contains inline markup that does not survive reST rendering and
    # duplicates what the Python reference already documents.
    text = "\n".join(lines).strip()
    if name.endswith((".from_bytes", ".to_bytes")) and text.startswith(_STDLIB_BYTE_CONVERSION):
        lines[:] = []
        return
    # The masked-tensor op wrappers share one autogenerated one-liner
    # ("Masking-aware application of abs_ to this MaskedTensor."). The
    # trailing underscore on the op name is read by reST as a link
    # reference and the text carries no information the method name does
    # not already convey, so it is dropped.
    if _MASKED_OPS_WRAPPER.match(text):
        lines[:] = []
        return
    # The masked reduction/normalization docstrings render into a colon
    # field block whose wrapped description lines are re-parsed as new
    # :keyword: fields (the field name is a whole phrase rather than an
    # identifier), so the argument block does not survive rendering here.
    # The parameters are already shown in the rendered signature, so the
    # argument block is dropped and the descriptive prose plus the worked
    # example are kept.
    if what == "function" and name.startswith("tensorplay.masked") and (
        any(re.match(r":keyword\s+\w+\s", ln) for ln in lines)
        or any(":keyword :attr:" in ln for ln in lines)
    ):
        arg_start = next((i for i, ln in enumerate(lines) if ln.startswith(":param ")), None)
        example_start = next((i for i, ln in enumerate(lines) if ln.startswith("Example::")), None)
        if arg_start is not None and example_start is not None and example_start > arg_start:
            lines[:] = lines[:arg_start] + [""] + lines[example_start:]
            return
    # Native ops whose __doc__ is just the generated C++ signature
    # ("op(Tensor a, *, int dim=0) -> Tensor"): rendered as rst it trips
    # inline-markup warnings and carries no information beyond the stub
    # signature autodoc already prints.
    if text and "\n" not in text and _SIGNATURE_ONLY.match(text):
        lines[:] = []


def setup(app):
    app.connect("autodoc-process-docstring", _strip_reference_assets)
