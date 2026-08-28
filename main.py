Replace everything inside your current main.py with the code below. This version makes Swagger show a pasteable Request body box and keeps the required /build-corpus behavior.

Then save with Ctrl + S, refresh http://127.0.0.1:8000/docs, click Try it out, paste the test JSON shown after the code, and click Execute.

Put this in main.py
python
import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any

import google_crc32c
from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse

app = FastAPI()

URI_RE = re.compile(r"^gs://[^/\s]+/.+$")
GENERATION_RE = re.compile(r"^[0-9]+$")
CRC32C_RE = re.compile(r"^[0-9a-f]{8}$")

TIME_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})"
    r"T(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,3}))?"
    r"(Z|[+-]\d{2}:\d{2})$"
)

ROW_KEYS = {"id", "entity", "eventTime", "revision", "text"}


def utf8_key(value: str) -> bytes:
    return value.encode("utf-8")


def compact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def sorted_codes(codes: set[str]) -> list[str]:
    return sorted(codes, key=utf8_key)


def crc32c_hex(content: str) -> str:
    return f"{google_crc32c.value(content.encode('utf-8')):08x}"


def parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None

    match = TIME_RE.fullmatch(value)
    if match is None:
        return None

    date_part, hour_s, minute_s, second_s, fraction, offset_s = match.groups()

    hour = int(hour_s)
    minute = int(minute_s)
    second = int(second_s)

    if hour > 23 or minute > 59 or second > 59:
        return None

    if offset_s == "Z":
        tz = timezone.utc
    else:
        sign = 1 if offset_s[0] == "+" else -1
        offset_hour = int(offset_s[1:3])
        offset_minute = int(offset_s[4:6])

        if offset_hour > 14 or offset_minute > 59:
            return None

        if offset_hour == 14 and offset_minute != 0:
            return None

        tz = timezone(
            timedelta(
                hours=sign * offset_hour,
                minutes=sign * offset_minute,
            )
        )

    try:
        year, month, day = map(int, date_part.split("-"))
        milliseconds = int((fraction or "").ljust(3, "0"))
        return datetime(
            year=year,
            month=month,
            day=day,
            hour=hour,
            minute=minute,
            second=second,
            microsecond=milliseconds * 1000,
            tzinfo=tz,
        )
    except ValueError:
        return None


def normalize_time(value: str) -> str | None:
    parsed = parse_time(value)
    if parsed is None:
        return None

    utc = parsed.astimezone(timezone.utc)
    milliseconds = utc.microsecond // 1000

    return (
        f"{utc.year:04d}-{utc.month:02d}-{utc.day:02d}"
        f"T{utc.hour:02d}:{utc.minute:02d}:{utc.second:02d}"
        f".{milliseconds:03d}Z"
    )


def canonicalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).lower()
    return " ".join(value.split())


def safe_revision(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= 9007199254740991
    )


def valid_row(row: Any) -> bool:
    if not isinstance(row, dict):
        return False

    if set(row.keys()) != ROW_KEYS:
        return False

    if not all(isinstance(row[key], str) for key in ("id", "entity", "eventTime", "text")):
        return False

    if not safe_revision(row["revision"]):
        return False

    return parse_time(row["eventTime"]) is not None


def valid_policy(policy: Any) -> tuple[datetime, datetime, float] | None:
    if not isinstance(policy, dict):
        return None

    if set(policy.keys()) != {"minTime", "maxTime", "contaminationThreshold"}:
        return None

    min_time = parse_time(policy["minTime"])
    max_time = parse_time(policy["maxTime"])
    threshold = policy["contaminationThreshold"]

    if min_time is None or max_time is None:
        return None

    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        return None

    threshold = float(threshold)

    if not math.isfinite(threshold) or threshold < 0 or threshold > 1:
        return None

    min_time = min_time.astimezone(timezone.utc)
    max_time = max_time.astimezone(timezone.utc)

    if min_time > max_time:
        return None

    return min_time, max_time, threshold


def bucket_split(entity: str) -> str:
    bucket = hashlib.sha256(entity.encode("utf-8")).digest()[0] % 10

    if bucket <= 5:
        return "train"
    if bucket <= 7:
        return "validation"
    return "test"


def words(text: str) -> set[str]:
    result = []
    current = []

    for char in text.lower():
        category = unicodedata.category(char)

        if category.startswith("L") or category.startswith("N"):
            current.append(char)
        else:
            if current:
                result.append("".join(current))
                current = []

    if current:
        result.append("".join(current))

    return set(result)


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0

    return len(left & right) / len(left | right)


def output_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "entity": row["entity"],
        "eventTime": row["eventTime"],
        "revision": row["revision"],
        "text": row["text"],
    }


def row_sort_key(row: dict[str, Any]) -> tuple[bytes, bytes]:
    serialized = compact_json(output_row(row)).encode("utf-8")
    return utf8_key(row["id"]), serialized


def split_digest(rows: list[dict[str, Any]]) -> str:
    content = b"".join(
        compact_json(output_row(row)).encode("utf-8") + b"\n"
        for row in rows
    )
    return hashlib.sha256(content).hexdigest()


@app.get("/")
def home():
    return {
        "message": "Corpus service is running",
        "docs": "/docs",
        "endpoint": "/build-corpus",
    }


@app.post("/build-corpus")
def build_corpus(
    body: Any = Body(
        ...,
        example={
            "policy": {
                "minTime": "2026-01-01T00:00:00Z",
                "maxTime": "2026-12-31T23:59:59Z",
                "contaminationThreshold": 0.8,
            },
            "objects": [],
        },
    )
):
    if not isinstance(body, dict) or "policy" not in body or "objects" not in body:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(body["objects"], list):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    policy_result = valid_policy(body["policy"])
    policy_valid = policy_result is not None

    if policy_valid:
        min_time, max_time, threshold = policy_result
    else:
        min_time = None
        max_time = None
        threshold = None

    rejected_objects = []
    rejected_rows = []
    lineage = []
    candidates = []

    for obj in body["objects"]:
        if not isinstance(obj, dict):
            rejected_objects.append(
                {
                    "uri": None,
                    "reasonCodes": [
                        "GENERATION_INVALID",
                        "SCHEMA_INVALID",
                        "URI_INVALID",
                    ],
                }
            )
            continue

        uri = obj.get("uri")
        generation = obj.get("generation")
        fetched_generation = obj.get("fetchedGeneration")
        crc = obj.get("crc32c")
        schema_id = obj.get("schemaId")
        content = obj.get("content")

        supplied_uri = uri if isinstance(uri, str) else None
        codes = set()

        if not isinstance(uri, str) or URI_RE.fullmatch(uri) is None:
            codes.add("URI_INVALID")

        generation_valid = (
            isinstance(generation, str)
            and GENERATION_RE.fullmatch(generation) is not None
            and isinstance(fetched_generation, str)
            and GENERATION_RE.fullmatch(fetched_generation) is not None
        )

        if not generation_valid:
            codes.add("GENERATION_INVALID")

        if generation != fetched_generation:
            codes.add("GENERATION_MISMATCH")

        crc_valid = isinstance(crc, str) and CRC32C_RE.fullmatch(crc) is not None

        if not crc_valid:
            codes.add("CRC32C_INVALID")

        if isinstance(content, str) and crc_valid and crc32c_hex(content) != crc:
            codes.add("CRC32C_MISMATCH")

        if not isinstance(schema_id, str) or schema_id != "training-v1":
            codes.add("SCHEMA_INVALID")

        parsed_rows = []

        if not isinstance(content, str):
            codes.add("SCHEMA_INVALID")
        else:
            non_blank_lines = [line for line in content.splitlines() if line.strip()]

            if not non_blank_lines:
                codes.add("SCHEMA_INVALID")

            for line in non_blank_lines:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    codes.add("JSONL_INVALID")
                    continue

                parsed_rows.append(row)

                if not valid_row(row):
                    codes.add("SCHEMA_INVALID")

        if codes:
            rejected_objects.append(
                {
                    "uri": supplied_uri,
                    "reasonCodes": sorted_codes(codes),
                }
            )
            continue

        lineage.append(
            {
                "uri": uri,
                "generation": generation,
                "crc32c": crc,
                "schemaId": schema_id,
            }
        )

        for row in parsed_rows:
            candidates.append(
                {
                    "id": row["id"],
                    "entity": canonicalize(row["entity"]),
                    "eventTime": normalize_time(row["eventTime"]),
                    "revision": row["revision"],
                    "text": canonicalize(row["text"]),
                }
            )

    grouped = {}

    for row in candidates:
        key = (row["entity"], row["eventTime"], row["text"])
        grouped.setdefault(key, []).append(row)

    retained = []

    for group in grouped.values():
        group.sort(key=lambda row: (-row["revision"], utf8_key(row["id"])))
        retained.append(group[0])

        for loser in group[1:]:
            rejected_rows.append(
                {
                    "id": loser["id"],
                    "reasonCodes": ["DUPLICATE"],
                }
            )

    if not policy_valid:
        for row in retained:
            rejected_rows.append(
                {
                    "id": row["id"],
                    "reasonCodes": ["POLICY_INVALID"],
                }
            )
        retained = []

    if policy_valid:
        allowed = []

        for row in retained:
            event_time = parse_time(row["eventTime"]).astimezone(timezone.utc)

            if min_time <= event_time <= max_time:
                allowed.append(row)
            else:
                rejected_rows.append(
                    {
                        "id": row["id"],
                        "reasonCodes": ["OUT_OF_WINDOW"],
                    }
                )

        retained = allowed

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for row in retained:
        splits[bucket_split(row["entity"])].append(row)

    train_word_sets = [words(row["text"]) for row in splits["train"]]

    for split_name in ("validation", "test"):
        kept = []

        for row in splits[split_name]:
            row_words = words(row["text"])

            contaminated = any(
                jaccard(row_words, train_words) >= threshold
                for train_words in train_word_sets
            )

            if contaminated:
                rejected_rows.append(
                    {
                        "id": row["id"],
                        "reasonCodes": ["TRAIN_CONTAMINATION"],
                    }
                )
            else:
                kept.append(row)

        splits[split_name] = kept

    for split_name in ("train", "validation", "test"):
        splits[split_name].sort(key=row_sort_key)

    rejected_objects.sort(
        key=lambda item: (
            b"" if item["uri"] is None else utf8_key(item["uri"]),
            compact_json(item).encode("utf-8"),
        )
    )

    rejected_rows.sort(
        key=lambda item: (
            utf8_key(item["id"]),
            compact_json(item).encode("utf-8"),
        )
    )

    lineage.sort(
        key=lambda item: (
            utf8_key(item["uri"]),
            compact_json(item).encode("utf-8"),
        )
    )

    return {
        "splits": {
            "train": [output_row(row) for row in splits["train"]],
            "validation": [output_row(row) for row in splits["validation"]],
            "test": [output_row(row) for row in splits["test"]],
        },
        "rejectedObjects": rejected_objects,
        "rejectedRows": rejected_rows,
        "digests": {
            "train": split_digest(splits["train"]),
            "validation": split_digest(splits["validation"]),
            "test": split_digest(splits["test"]),
        },
        "lineage": lineage,
    }