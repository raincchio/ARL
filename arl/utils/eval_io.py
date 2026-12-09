"""Persistent records shared by the asynchronous evaluation worker and scheduler."""
import errno
import json


def storage_error(exc):
    return exc.errno in (errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EFBIG, errno.EIO,
                         errno.EACCES, errno.EPERM)


def published_checkpoints(path):
    """Legacy writers append JSONL. A partial last line is still unpublished."""
    try:
        with path.open() as stream:
            records = [json.loads(line) for line in stream if line.endswith("\n") and line.strip()]
    except FileNotFoundError:
        return {}
    return {record["name"]: record for record in records}


def _metrics_lines(path):
    try:
        return path.read_text().splitlines()
    except FileNotFoundError:
        return []


def _parse(line):
    try:
        row = json.loads(line)
        return row if isinstance(row, dict) else {}
    except ValueError:
        return {}  # Preserve malformed historical lines when updating another result.


def saved_result(path, name, weights):
    for line in reversed(_metrics_lines(path)):
        row = _parse(line)
        if row.get("checkpoint") == name and row.get("weights") == str(weights):
            return row
    return None


def write_result(path, row):
    lines = [line for line in _metrics_lines(path)
             if line.strip() and _parse(line).get("checkpoint") != row["checkpoint"]]
    lines.append(json.dumps(row, ensure_ascii=False, default=float))
    def order(line):
        record = _parse(line)
        return record.get("step", -1), record.get("batch") or 0

    lines.sort(key=order)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
