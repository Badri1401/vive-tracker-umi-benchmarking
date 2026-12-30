"""The one way a script gives up (SPEC 0.3): a code, a sentence that says what to do, exit code 2."""
import sys
from typing import Callable, Optional


class Stop(Exception):
    """A planned end of a run. `code` is one of the codes of SPEC section 6."""

    def __init__(self, code: str, text: str):
        super().__init__(f"STOP [{code}]: {text}")
        self.code = code
        self.text = text


def run_main(fn: Callable[[], Optional[int]]) -> int:
    """Run `fn`; on Stop print it and give exit code 2. Use as `sys.exit(run_main(main))`."""
    try:
        result = fn()
    except Stop as stop:
        print(stop, file=sys.stderr, flush=True)
        return 2
    return 0 if result is None else int(result)
