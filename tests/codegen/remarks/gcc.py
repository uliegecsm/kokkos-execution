import dataclasses
import gzip
import pathlib
import typing

import ijson


@dataclasses.dataclass(frozen=True, kw_only=True)
class InliningRemark:
    callee: str
    caller: str
    inlined: bool

PREFIXES = {
    'success': (('Inlining ', False), ('Inlined ', False)),
    'failure': (('not inlinable:', True), ('Not inlining ', False)),
}

def walk(records: typing.Iterable[dict[str, typing.Any]]) -> typing.Iterator[dict[str, typing.Any]]:
    """
    Recursively yield each optimization record and its children.
    """
    for record in records:
        yield record
        if 'children' in record:
            yield from walk(record['children'])

def strip_uid(name: str) -> str:
    """
    Remove the numeric UID suffix appended to a GCC symbol-table node name.
    """
    head, sep, uid = name.rpartition('/')
    return head if sep and uid.isdecimal() else name

class Report:
    def __init__(self, path: pathlib.Path) -> None:
        self.path: typing.Final = path

    def parse(self, predicate: typing.Callable[[InliningRemark], bool] | None = None) -> list[InliningRemark]:
        remarks: list[InliningRemark] = []

        with gzip.open(self.path, 'rb') as stream:
            for record in walk(ijson.items(stream, 'item.item')):
                kind = record.get('kind')
                if not isinstance(kind, str) or (prefixes := PREFIXES.get(kind)) is None:
                    continue

                message = record.get('message', ())
                text = ''.join([item for item in message if type(item) is str]).lstrip()

                for prefix, caller_first in prefixes:
                    if text.startswith(prefix):
                        nodes = tuple(
                            item['symtab_node'] for item in message
                            if isinstance(item, dict) and isinstance(item.get('symtab_node'), str)
                        )
                        if len(nodes) < 2:
                            continue
                        first, second = nodes[:2]
                        caller, callee = (first, second) if caller_first else (second, first)
                        remark = InliningRemark(
                            callee=strip_uid(callee),
                            caller=strip_uid(caller),
                            inlined=kind == 'success',
                        )
                        if (predicate is not None and predicate(remark)) or (predicate is None):
                            remarks.append(remark)
                        break

        return remarks
