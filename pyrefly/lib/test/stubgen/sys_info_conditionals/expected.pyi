# @generated
from typing import Literal
from _typeshed import Incomplete

import os
import sys
from typing import TYPE_CHECKING

RUNTIME_FLAG: Literal[True] = True

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

if sys.version_info >= (3, 11) and TYPE_CHECKING:
    from typing import Never

if TYPE_CHECKING and sys.platform == "win32":
    from ctypes import WinDLL

if sys.version_info >= (3, 11) and not TYPE_CHECKING:
    from _runtime_only import RuntimeOnly

from typing import Any

if sys.platform == "win32":
    PLATFORM_NAME = "windows"
    DYNAMIC_VALUE: Incomplete

    def platform_func(x: int) -> str: ...
elif sys.platform == "darwin":
    PLATFORM_NAME = "macos"

    def platform_func(x: int) -> str: ...
else:
    PLATFORM_NAME: Literal['other'] = "other"
    DYNAMIC_VALUE: object

    def platform_func(x: int) -> str: ...

if sys.platform.startswith("linux"):
    def linux_only() -> None: ...

if sys.platform in ("linux", "darwin"):
    def posix_only() -> None: ...

if os.name == "nt":
    def nt_only() -> None: ...
else:
    def non_nt_only() -> None: ...

if sys.platform == "win32":
    if sys.version_info >= (3, 11):
        def win_py311() -> None: ...

if sys.platform == "win32":
    ...
else:
    def unix_fallback() -> None: ...

if sys.platform == "win32":
    def win_only() -> None: ...


class PlatformService:
    if sys.platform == "win32":
        HANDLE_TYPE: str = "win"

        def open(self) -> int: ...
    else:
        HANDLE_TYPE: str = "unix"

        def open(self) -> int: ...

    if sys.version_info >= (3, 12):
        def modern(self) -> Self: ...
