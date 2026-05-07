"""Terminal color & style helpers (ANSI escape codes, zero deps)."""

# -- 样式 --
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

# -- 前景色 --
CYAN = "\033[36m"
GREEN = "\033[32m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
YELLOW = "\033[33m"
RED = "\033[31m"
WHITE = "\033[37m"

# -- 鲜明的模块色 --
COLORS = {
    "ASR": CYAN,
    "NLU": GREEN,
    "Rec": BLUE,
    "Rank": MAGENTA,
    "FM": YELLOW,
    "OK": GREEN,
}


def tag(label: str) -> str:
    """Return a color-wrapped tag like '[ASR]'."""
    c = COLORS.get(label, WHITE)
    return f"{BOLD}{c}[{label}]{RESET}"


def warn(msg: str) -> str:
    return f"{YELLOW}{msg}{RESET}"


def err(msg: str) -> str:
    return f"{RED}{msg}{RESET}"


def dim(msg: str) -> str:
    return f"{DIM}{msg}{RESET}"


def link(url: str) -> str:
    return f"{DIM}{url}{RESET}"
