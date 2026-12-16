# Request route enum distinguishing source, target, and transferred-cache execution paths.

from enum import StrEnum


class Route(StrEnum):
    SOURCE = "source"
    TARGET = "target"
    TRANSFER = "transfer"
