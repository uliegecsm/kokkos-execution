import typing


class InliningRemark(typing.Protocol):
    """
    A compiler remark about an inlining decision.
    """

    @property
    def callee(self) -> str: ...

    @property
    def caller(self) -> str: ...

    @property
    def inlined(self) -> bool: ...
