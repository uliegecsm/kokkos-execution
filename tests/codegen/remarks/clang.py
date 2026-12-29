import dataclasses
import pathlib
import typing

import yaml

from tests.codegen.demangle import demangle


class RemarkLoader(yaml.CSafeLoader):
    """
    YAML loader for LLVM optimizer remarks.
    """

def construct_llvm_remark(
    loader: yaml.SafeLoader,
    tag_suffix: str,
    node: yaml.Node,
) -> dict[typing.Hashable, typing.Any]:
    """
    Construct an LLVM optimizer remark and preserve its YAML tag.
    """
    if not isinstance(node, yaml.MappingNode):
        raise TypeError(f'Expected a YAML mapping, got {type(node).__name__}.')

    record = loader.construct_mapping(node, deep=True)
    record['_kind'] = tag_suffix
    return record

RemarkLoader.add_multi_constructor('!', construct_llvm_remark)

@dataclasses.dataclass(frozen=True, kw_only=True)
class InliningRemark:
    """
    LLVM optimizer inlining remark.

    See also https://llvm.org/docs/Remarks.html.
    """
    callee: str
    caller: str
    inlined: bool

    cost: int | None = None
    threshold: int | None = None

    @classmethod
    def parse(cls, record: dict[typing.Hashable, typing.Any]) -> typing.Self | None:
        """
        Read an LLVM optimizer inlining remark.

        Return :py:ref:`None` if the record is not about an inlining decision.
        """
        if record.get('Pass') != 'inline':
            return None

        if record.get('_kind') not in {'Passed', 'Missed'}:
            return None

        # The inline remark arguments contain Callee, Caller, Cost, Threshold,
        # and potentially other information.
        args: dict[typing.Hashable, typing.Any] = {}

        for argument in record.get('Args', []):
            if isinstance(argument, dict):
                args.update(argument)

        callee = args.get('Callee')
        caller = args.get('Caller')

        if not isinstance(callee, str) or not isinstance(caller, str):
            return None

        return cls(
            callee=demangle(callee),
            caller=demangle(caller),
            inlined=record['_kind'] == 'Passed',
            cost=int(args['Cost']) if args.get('Cost') is not None else None,
            threshold=int(args['Threshold']) if args.get('Threshold') is not None else None,
        )

class Report:
    def __init__(self, path: pathlib.Path) -> None:
        self.path: typing.Final = path

    def parse(self, predicate: typing.Callable[[InliningRemark], bool] | None = None) -> tuple[InliningRemark, ...]:
        with self.path.open(encoding='utf-8') as stream:
            return tuple(
                remark
                for record in yaml.load_all(stream, Loader=RemarkLoader)
                if isinstance(record, dict)
                if (remark := InliningRemark.parse(record)) is not None and ((predicate is not None and predicate(remark)) or (predicate is None))
            )
