"""Read two real terminal key sequences without invoking the model."""

import os
import select
import sys
import termios
import tty


def read_key(fd: int) -> bytes:
    data = os.read(fd, 1)
    while select.select([fd], [], [], 0.15)[0]:
        data += os.read(fd, 64)
    return data


def key_test() -> None:
    if not sys.stdin.isatty():
        raise ValueError("Run --key-test in an interactive terminal.")
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    samples = []
    try:
        for label in ("Enter", "Shift+Enter"):
            print(f"Press {label} once: ", end="", flush=True)
            tty.setraw(fd)
            data = read_key(fd)
            termios.tcsetattr(fd, termios.TCSADRAIN, original)
            if b"\x03" in data:
                return
            samples.append(data)
            print(f"{data!r}  hex={data.hex(' ')}")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)
    if samples[0] == samples[1]:
        print("Identical sequences: this terminal does not distinguish Shift+Enter. Configure a key mapping.")
    else:
        print("Distinct sequences. Share these two lines to diagnose the binding.")
