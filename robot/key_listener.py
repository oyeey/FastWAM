"""非阻塞键盘监听（后台线程）。

- tty 下用 termios cbreak 模式，按单键立即生效（Enter/s/f/b 无需回车确认）；
- 方向键和 PageUp/PageDown 的终端转义序列解析为 up/down/left/right/pageup/pagedown；
- stdin 不是 tty（管道/重定向）时使用相同解析，便于脚本化测试；
- 线程安全的队列取键，主循环按需消费。
"""

from __future__ import annotations

import atexit
import os
import queue
import select
import sys
import threading

_ESCAPE_KEYS = {
    "[A": "up",
    "[B": "down",
    "[C": "right",
    "[D": "left",
    "OA": "up",
    "OB": "down",
    "OC": "right",
    "OD": "left",
    "[5~": "pageup",
    "[6~": "pagedown",
}
_ARROW_FINALS = {"A": "up", "B": "down", "C": "right", "D": "left"}


class KeyListener:
    def __init__(self):
        self._q: queue.Queue[str] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._stop = threading.Event()
        self._term_lock = threading.Lock()
        self._term_fd: int | None = None
        self._term_old = None
        atexit.register(self._restore_terminal)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        try:
            fd = sys.stdin.fileno()
        except (AttributeError, OSError):
            fd = None
        is_tty = fd is not None and sys.stdin.isatty()
        if is_tty:
            import termios
            import tty

            old = termios.tcgetattr(fd)
            with self._term_lock:
                self._term_fd = fd
                self._term_old = old
            # TCSANOW 立即生效且保留输入队列；默认 TCSAFLUSH 会丢弃已排队未读的按键
            # （线程启动延迟时，启动前就按下的键会被冲掉，主循环干等）
            tty.setcbreak(fd, when=termios.TCSANOW)
        try:
            while not self._stop.is_set():
                key = self._read_key(fd)
                if key == "":
                    break
                if key is not None:
                    self._q.put(key)
        finally:
            if is_tty:
                self._restore_terminal()

    @staticmethod
    def _read_char(fd: int | None) -> str:
        if fd is None:
            return sys.stdin.read(1)
        data = os.read(fd, 1)
        return "" if not data else data.decode("utf-8", errors="replace")

    def _read_key(self, fd: int | None) -> str | None:
        ch = self._read_char(fd)
        if ch != "\x1b":
            return ch

        sequence = ""
        while len(sequence) < 8:
            if fd is not None and not select.select([fd], [], [], 0.05)[0]:
                return "\x1b" if not sequence else None
            ch = self._read_char(fd)
            if ch == "":
                return "\x1b" if not sequence else None
            sequence += ch
            if len(sequence) == 1:
                if ch not in ("[", "O"):
                    return ch
                continue
            if ch.isalpha() or ch == "~":
                break
        if sequence in _ESCAPE_KEYS:
            return _ESCAPE_KEYS[sequence]
        if sequence.startswith(("[", "O")) and sequence[-1:] in _ARROW_FINALS:
            return _ARROW_FINALS[sequence[-1]]
        if sequence.endswith("5~"):
            return "pageup"
        if sequence.endswith("6~"):
            return "pagedown"
        return None

    def _restore_terminal(self) -> None:
        """恢复终端设置（幂等，可在任意线程调用）。

        监听线程阻塞在 read(1) 时，进程退出不会执行其 finally（daemon 线程），
        因此主线程必须在退出前主动恢复，否则终端会一直停留在无回显状态。
        """
        with self._term_lock:
            if self._term_old is None:
                return
            import termios

            try:
                termios.tcsetattr(self._term_fd, termios.TCSADRAIN, self._term_old)
            except Exception:
                pass
            self._term_old = None

    def get_key(self, timeout: float = 0.0) -> str | None:
        """取一个按键（非阻塞/带超时），没有返回 None。Enter 归一化为 '\\n'。"""
        try:
            ch = self._q.get(timeout=timeout)
            return "\n" if ch in ("\r", "\n") else ch
        except queue.Empty:
            return None

    def drain(self) -> list[str]:
        """取走全部积压按键（状态切换时清空，避免串键）。"""
        keys = []
        while True:
            try:
                ch = self._q.get_nowait()
                keys.append("\n" if ch in ("\r", "\n") else ch)
            except queue.Empty:
                return keys

    def stop(self) -> None:
        """停止监听并立即恢复终端（不等后台线程）。"""
        self._stop.set()
        self._restore_terminal()
