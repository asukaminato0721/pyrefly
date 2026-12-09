# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
from typing import TYPE_CHECKING

RUNTIME_FLAG = True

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

if not TYPE_CHECKING:
    from _runtime_only import DroppedBranch
else:
    from typing import Any

if sys.platform == "win32":
    PLATFORM_NAME = "windows"
    DYNAMIC_VALUE = object()

    def platform_func(x: int) -> str:
        return str(x)
elif sys.platform == "darwin":
    PLATFORM_NAME = "macos"

    def platform_func(x: int) -> str:
        return str(x)
else:
    PLATFORM_NAME = "other"
    DYNAMIC_VALUE = object()

    def platform_func(x: int) -> str:
        return str(x)


if sys.platform.startswith("linux"):

    def linux_only() -> None:
        pass


if sys.platform in ("linux", "darwin"):

    def posix_only() -> None:
        pass


if os.name == "nt":

    def nt_only() -> None:
        pass
else:

    def non_nt_only() -> None:
        pass


if sys.platform == "win32":
    if sys.version_info >= (3, 11):

        def win_py311() -> None:
            pass


if sys.platform == "win32":
    _private_win = 1
else:

    def unix_fallback() -> None:
        pass


if sys.platform == "win32":

    def win_only() -> None:
        pass
else:
    _private_else = 1

if sys.platform == "win32":
    _private_all = 1

if sys.version_info >= (3, 11) and RUNTIME_FLAG:

    def dropped_runtime_guard() -> None:
        pass


if sys.platform == "win32" and RUNTIME_FLAG:

    def dropped_platform_runtime_guard() -> None:
        pass


if sys.platform != "win32" or RUNTIME_FLAG:

    def dropped_short_circuit_or() -> None:
        pass


if not (sys.platform == "win32" and RUNTIME_FLAG):

    def dropped_nested_runtime_guard() -> None:
        pass


if (sys.platform == "win32" and RUNTIME_FLAG) == False:

    def dropped_comparison_runtime_guard() -> None:
        pass


class PlatformService:
    if sys.platform == "win32":
        HANDLE_TYPE: str = "win"

        def open(self) -> int:
            return 1
    else:
        HANDLE_TYPE: str = "unix"

        def open(self) -> int:
            return 2

    if sys.version_info >= (3, 12):

        def modern(self) -> Self:
            return self
