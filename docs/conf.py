import os
import tomllib
from pathlib import Path

project = "tachys"
# No trailing period: the theme footer renders "© Copyright {copyright}."
copyright = "2026, The Simons Foundation, Inc"
author = "Riccardo Rende"
# The version of the package; the templates show it as {{ release }}.
with open(Path(__file__).parents[1] / "pyproject.toml", "rb") as f:
    release = tomllib.load(f)["project"]["version"]
# The papers of papers.html and of the landing page, as the templates' `papers`.
with open(Path(__file__).parent / "papers.toml", "rb") as f:
    html_context = {"papers": tomllib.load(f)["paper"]}

extensions = [
    "myst_parser",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "amsmath",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# README.md holds build instructions for contributors, not site content.
exclude_patterns = ["_build", "README.md"]

# The documentation hub holds the master toctree; the site root (index.html) is a
# standalone animated landing page rendered from _templates/landing.html.
root_doc = "contents"

templates_path = ["_templates"]
# benchmarks.html is likewise standalone: it reads its whole dataset at runtime
# from the tachys_benchmarks repository (see benchmarks_src below).
# papers.html is standalone too; it renders the list in papers.toml, whose first
# three entries also appear on the landing page.
html_additional_pages = {
    "index": "landing.html",
    "benchmarks": "benchmarks.html",
    "papers": "papers.html",
}

# The theme of the JAX and Flax docs: the left sidebar holds the logo, the
# search field and the whole site navigation, grouped by the captions of the
# toctrees in contents.md; there are no navigation links in a top bar.
html_theme = "sphinx_book_theme"
html_title = "tachys"
# The browser-tab icon: the mark alone, as on the standalone pages; the wordmark
# (logo.svg) is unreadable at tab size.
html_favicon = "_static/logo-mark.svg"
html_static_path = ["_static"]
# The benchmark data lives in github.com/tachys-dev/tachys_benchmarks, so new
# results need no commit here: benchmarks.html and the landing page load it in
# the browser from that repository's GitHub Pages site. To preview unpublished
# edits, set TACHYS_BENCHMARKS to a checkout of it (a relative path starts from
# the root of this repository, not from docs/, where Sphinx runs this file): the
# file is then copied into the build and loaded from there.
_benchmarks = os.environ.get("TACHYS_BENCHMARKS")
if _benchmarks:
    _data = (Path(__file__).parents[1] / Path(_benchmarks).expanduser()).resolve()
    _data = _data / "benchmarks-data.js"
    if not _data.is_file():
        raise FileNotFoundError(f"TACHYS_BENCHMARKS: {_data} does not exist")
    html_static_path.append(str(_data))
    html_context["benchmarks_src"] = "_static/benchmarks-data.js"
else:
    html_context["benchmarks_src"] = (
        "https://tachys-dev.github.io/tachys_benchmarks/benchmarks-data.js"
    )
html_css_files = ["custom.css"]
html_show_sourcelink = False

html_theme_options = {
    "logo": {
        "text": "tachys",
        "image_light": "_static/logo-mark.svg",
        "image_dark": "_static/logo-mark.svg",
    },
    "repository_url": "https://github.com/tachys-dev/tachys",
    "use_repository_button": True,
    "use_download_button": False,
    # Unless set, pydata-sphinx-theme adds a top bar holding a second search field.
    "navbar_persistent": [],
    "show_toc_level": 2,
    "footer_content_items": ["copyright.html", "sphinx-version.html"],
    "pygments_light_style": "friendly",
    "pygments_dark_style": "monokai",
}
