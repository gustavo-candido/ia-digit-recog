import re
import sys
from contextlib import contextmanager
from pathlib import Path

ANSI_COLORS = re.compile(r"\x1b\[[0-9;]*m")

class OutputWriter:
    def __init__(self, file, terminal):
        self.file = file
        self.terminal = terminal

    def write(self, text: str) -> int:
        self.file.write(ANSI_COLORS.sub("", text))
        if self.terminal is not None:
            self.terminal.write(text)
        return len(text)

    def flush(self):
        self.file.flush()
        if self.terminal is not None:
            self.terminal.flush()

@contextmanager
def write_output(path: Path, show_on_terminal: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    terminal = sys.stdout
    shown = terminal if show_on_terminal else None

    with open(path, "w", encoding="utf-8") as file:
        sys.stdout = OutputWriter(file, shown)
        try:
            yield
        finally:
            sys.stdout = terminal

    print(f"output saved to {path}")
