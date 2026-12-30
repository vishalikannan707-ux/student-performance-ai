"""SQLite storage for student records, plus upload validation."""
import math
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

from student_info import add_student_info

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "students.db"
TEXT = ["Student_Name", "Class", "Year", "Section", "Department"]
LIMITS = {"Study_Hours": 24, "Attendance": 100, "Assignments": 10, "Previous_Marks": 100}
NUMBERS = list(LIMITS) + ["Result"]
COLUMNS = ["Student_ID"] + TEXT + NUMBERS


def connect():
    return sqlite3.connect(DB_PATH, timeout=10)


def init_db():
    """Create the table and import student_data.csv once, on first run only."""
    with closing(connect()) as con, con:
        con.execute("BEGIN IMMEDIATE")
        cols = ", ".join([f'"{c}" TEXT' for c in TEXT] + [f'"{c}" REAL' for c in NUMBERS])
        con.execute("CREATE TABLE IF NOT EXISTS students "
                    f'("Student_ID" TEXT PRIMARY KEY COLLATE NOCASE NOT NULL, {cols})')
        if con.execute("PRAGMA user_version").fetchone()[0]:
            return
        csv = BASE / "student_data.csv"
        if csv.exists():
            data = add_student_info(pd.read_csv(csv)).rename(columns={"Class_Year": "Year"})
            _insert(con, data.reindex(columns=COLUMNS).to_dict("records"))
        con.execute("PRAGMA user_version = 1")


def _clean(value):
    return None if pd.isna(value) or value == "" else value


def _insert(con, rows):
    names = ", ".join(f'"{c}"' for c in COLUMNS)
    marks = ", ".join("?" * len(COLUMNS))
    con.executemany(f"INSERT INTO students ({names}) VALUES ({marks})",
                    [[_clean(r.get(c)) for c in COLUMNS] for r in rows])


def load_students():
    with closing(connect()) as con:
        df = pd.read_sql("SELECT * FROM students ORDER BY Student_ID", con)
    df[NUMBERS] = df[NUMBERS].apply(pd.to_numeric)
    return df


def backup():
    folder = BASE / "backups"
    folder.mkdir(exist_ok=True)
    target = folder / f"students_{datetime.now():%Y%m%d_%H%M%S_%f}.db"
    with closing(connect()) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)


def insert_students(rows):
    """All or nothing. A repeated Student_ID raises sqlite3.IntegrityError."""
    with closing(connect()) as con, con:
        _insert(con, rows)


def update_students(changes):
    """changes: {student_id: {column: new_value}}. Backs up first."""
    backup()
    with closing(connect()) as con, con:
        for sid, values in changes.items():
            fields = [c for c in values if c in COLUMNS[1:]]
            sets = ", ".join(f'"{c}" = ?' for c in fields)
            con.execute(f'UPDATE students SET {sets} WHERE "Student_ID" = ?',
                        [_clean(values[c]) for c in fields] + [sid])


def delete_students(ids):
    backup()
    with closing(connect()) as con, con:
        con.executemany('DELETE FROM students WHERE "Student_ID" = ?', [(i,) for i in ids])


ALIASES = {
    "studentid": "Student_ID", "id": "Student_ID", "studentname": "Student_Name",
    "name": "Student_Name", "class": "Class", "year": "Year", "classyear": "Year",
    "section": "Section", "department": "Department", "studyhours": "Study_Hours",
    "attendance": "Attendance", "assignments": "Assignments",
    "assignmentscompleted": "Assignments", "previousmarks": "Previous_Marks",
    "result": "Result", "actualresult": "Result",
}


def read_upload(file):
    reader = pd.read_csv if file.name.lower().endswith(".csv") else pd.read_excel
    raw = reader(file, dtype=str)
    keys = ["".join(ch for ch in str(c).lower() if ch.isalnum()) for c in raw.columns]
    raw.columns = [ALIASES.get(k, f"ignored_{i}") for i, k in enumerate(keys)]
    if "Student_ID" not in raw.columns:
        raise ValueError("The file needs a Student_ID column.")
    if raw.columns.duplicated().any():
        raise ValueError("Two columns in the file mean the same field. Remove one.")
    return raw[[c for c in COLUMNS if c in raw.columns]].fillna("")


def parse_row(raw):
    """Return only the filled cells, validated."""
    row = {}
    for column, value in raw.items():
        value = str(value).strip()
        if not value or value == "Not set":
            continue
        if column == "Result":
            lookup = {"pass": 1, "1": 1, "1.0": 1, "fail": 0, "0": 0, "0.0": 0}
            if value.lower() == "unknown":
                continue
            if value.lower() not in lookup:
                raise ValueError("Result must be Pass or Fail")
            value = lookup[value.lower()]
        elif column in LIMITS:
            try:
                value = float(value)
            except ValueError:
                raise ValueError(f"{column} is not a number")
            if not (math.isfinite(value) and 0 <= value <= LIMITS[column]):
                raise ValueError(f"{column} must be 0 to {LIMITS[column]}")
        elif value.startswith(("=", "+", "@")):
            raise ValueError(f"{column} cannot start with = + or @")
        row[column] = value.upper() if column == "Student_ID" else value
    return row


def plan_import(raw):
    """Sort uploaded rows into new, changed, unchanged and rejected."""
    stored = {r["Student_ID"].upper(): r for r in load_students().to_dict("records")}
    ids = raw["Student_ID"].str.strip().str.upper()
    repeated = set(ids[ids.duplicated()])
    new, changes, preview, errors, same = [], {}, [], [], 0
    for line, (sid, record) in enumerate(zip(ids, raw.to_dict("records")), start=2):
        try:
            if not sid:
                raise ValueError("Student_ID is blank")
            if sid in repeated:
                raise ValueError("Student_ID appears more than once in this file")
            row = parse_row(record)
            old = stored.get(sid)
            if old is None:
                if "Student_Name" not in row:
                    raise ValueError("A new student needs a name")
                new.append(row)
                continue
            diff = {}
            for column, value in row.items():
                before = old[column]
                if column == "Student_ID":
                    continue
                if column in NUMBERS:
                    equal = pd.notna(before) and math.isclose(before, value, abs_tol=1e-9)
                else:
                    equal = before == value
                if not equal:
                    diff[column] = value
                    preview.append({"Student_ID": old["Student_ID"], "Field": column,
                                    "Current": "" if pd.isna(before) else str(before),
                                    "New": str(value)})
            if diff:
                changes[old["Student_ID"]] = diff
            else:
                same += 1
        except ValueError as error:
            errors.append({"Row": line, "Student_ID": sid, "Problem": str(error)})
    return new, changes, preview, errors, same