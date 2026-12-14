"""Shared litecode colors and Markdown syntax highlighting."""

from pygments.style import Style
from pygments.token import Comment, Generic, Keyword, Name, Number, Operator, Punctuation, String, Text
from rich.markdown import Markdown
from rich.style import Style as RichStyle
from rich.syntax import PygmentsSyntaxTheme
from rich.theme import Theme

ACCENT = "#59D1EB"
AGENT_COLOR = "#569CFF"
MUTED_COLOR = "#9A9A9A"
TEXT_COLOR = "#d4d4d4"
TOOL_COLOR = MUTED_COLOR
NOTICE_COLOR = TOOL_COLOR
BACKGROUND = "#1e1e1e"
SELECTION_BACKGROUND = "#164e73"
SELECTION_FOREGROUND = "#ffffff"
SHELL_COLOR = "#C792EA"
ERROR_COLOR = "#FF8787"
SUCCESS_COLOR = "#85C99B"
WARNING_COLOR = "#E8B969"

THEME = Theme(
    {
        "cyan": AGENT_COLOR,
        "dim": RichStyle(color=MUTED_COLOR, dim=False),
        "yellow": TOOL_COLOR,
        "green": TOOL_COLOR,
        "bold yellow": f"bold {TOOL_COLOR}",
        "bold green": f"bold {TOOL_COLOR}",
        "markdown.text": TEXT_COLOR,
        "markdown.paragraph": TEXT_COLOR,
        "markdown.code": f"{TEXT_COLOR} on {BACKGROUND}",
        "markdown.code_block": TEXT_COLOR,
        "markdown.link": f"underline {TEXT_COLOR}",
        "markdown.link_url": f"underline {TEXT_COLOR}",
        "markdown.strong": f"bold {TEXT_COLOR}",
        "markdown.em": f"italic {TEXT_COLOR}",
        "markdown.emph": f"italic {TEXT_COLOR}",
        "markdown.list": TEXT_COLOR,
        "markdown.item.bullet": f"bold {TEXT_COLOR}",
        "markdown.item.number": TEXT_COLOR,
        "markdown.table.header": f"bold {TEXT_COLOR}",
        "markdown.table.border": MUTED_COLOR,
        "markdown.block_quote": MUTED_COLOR,
        "markdown.hr": MUTED_COLOR,
        "markdown.kbd": f"bold {TOOL_COLOR}",
        "table.header": f"bold {AGENT_COLOR}",
        **{f"markdown.h{level}": f"bold {TEXT_COLOR}" for level in range(1, 7)},
    }
)


class LitecodeCodeStyle(Style):
    background_color = BACKGROUND
    styles = {
        Text: TEXT_COLOR,
        Comment: MUTED_COLOR,
        Keyword: f"bold {TEXT_COLOR}",
        Name: TEXT_COLOR,
        Name.Function: TEXT_COLOR,
        Name.Class: TEXT_COLOR,
        Name.Builtin: TEXT_COLOR,
        String: TOOL_COLOR,
        Number: TOOL_COLOR,
        Operator: TEXT_COLOR,
        Punctuation: TEXT_COLOR,
        Generic: TEXT_COLOR,
    }


class LitecodeMarkdown(Markdown):
    def __init__(self, markup: str, **kwargs):
        super().__init__(markup, code_theme=PygmentsSyntaxTheme(LitecodeCodeStyle), **kwargs)
