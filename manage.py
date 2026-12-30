"""The Manage Data page: upload, register, edit and delete."""
import sqlite3

import pandas as pd
import streamlit as st

import db


def done(message):
    st.session_state["flash"] = message
    st.rerun()


def student_fields(current):
    values = {}
    left, right = st.columns(2)
    for i, column in enumerate(db.TEXT):
        box = left if i % 2 == 0 else right
        old = current.get(column)
        values[column] = box.text_input(column.replace("_", " "),
                                        "" if pd.isna(old) else str(old))
    for i, (column, top) in enumerate(db.LIMITS.items()):
        box = left if i % 2 == 0 else right
        old = current.get(column)
        values[column] = box.number_input(
            f"{column.replace('_', ' ')} (0 to {top})", 0.0, float(top),
            None if pd.isna(old) else float(old))
    options = ["Unknown", "Pass", "Fail"]
    old = current.get("Result")
    values["Result"] = st.selectbox(
        "Actual result", options, 0 if pd.isna(old) else (1 if old == 1 else 2))
    return values


def checked(values):
    """Validate form input; blank fields become None."""
    row = db.parse_row({k: "" if v is None else v for k, v in values.items()})
    if "Student_Name" not in row:
        raise ValueError("Student name is required")
    return {c: row.get(c) for c in values}


def upload_tab():
    st.caption("Uploads only add or update. Students missing from a file are kept, "
               "and blank cells never erase saved values.")
    template = pd.DataFrame(columns=db.COLUMNS).to_csv(index=False)
    st.download_button("Download blank template", template, "student_template.csv")
    file = st.file_uploader("CSV or Excel file", type=["csv", "xlsx"])
    if not file:
        return
    try:
        new, changes, preview, errors, same = db.plan_import(db.read_upload(file))
    except Exception as error:
        st.error(f"Could not read the file: {error}")
        return

    for box, (label, value) in zip(st.columns(4), [
            ("New", len(new)), ("To update", len(changes)),
            ("Unchanged", same), ("Rejected", len(errors))]):
        box.metric(label, value)
    if errors:
        st.warning("Rejected rows will not be saved.")
        st.dataframe(pd.DataFrame(errors), hide_index=True)

    if new:
        st.subheader("New students")
        st.dataframe(pd.DataFrame(new), hide_index=True)
        if st.button(f"Add {len(new)} new students"):
            try:
                db.insert_students(new)
            except sqlite3.IntegrityError:
                st.error("A Student_ID was just added elsewhere. Nothing was saved.")
            else:
                done(f"Added {len(new)} students.")

    if changes:
        st.subheader("Changes to existing students")
        st.dataframe(pd.DataFrame(preview), hide_index=True)
        # The key changes with the preview, so an old tick never carries over
        if st.checkbox(f"I reviewed the changes to {len(changes)} students",
                       key=f"ok_{hash(str(preview))}"):
            if st.button("Update existing students"):
                db.update_students(changes)
                done(f"Updated {len(changes)} students. A backup was saved first.")


def add_tab():
    with st.form("register"):
        sid = st.text_input("Student ID")
        values = student_fields({})
        if st.form_submit_button("Register student"):
            try:
                if not sid.strip():
                    raise ValueError("Student ID is required")
                row = checked(values)
                row["Student_ID"] = sid.strip().upper()
                db.insert_students([row])
            except sqlite3.IntegrityError:
                st.error("That Student ID already exists. Use the Edit tab.")
            except ValueError as error:
                st.error(str(error))
            else:
                done(f"Registered {row['Student_ID']}.")


def edit_tab(df):
    sid = st.selectbox("Student to edit", df["Student_ID"], index=None,
                       placeholder="Type an ID")
    if not sid:
        return
    current = df[df["Student_ID"] == sid].iloc[0]
    with st.form(f"edit_{sid}"):
        values = student_fields(current)
        if st.form_submit_button("Save changes"):
            try:
                db.update_students({sid: checked(values)})
            except ValueError as error:
                st.error(str(error))
            else:
                done(f"Saved {sid}.")


def delete_tab(df):
    names = dict(zip(df["Student_ID"], df["Student_Name"]))
    ids = st.multiselect("Students to delete", list(names),
                         format_func=lambda i: f"{i}: {names.get(i)}")
    if ids:
        st.warning(f"This removes {len(ids)} students. A backup is saved first.")
        word = st.text_input("Type DELETE to confirm", key=f"del_{'_'.join(ids)}")
        if st.button("Delete students", disabled=word != "DELETE"):
            db.delete_students(ids)
            done(f"Deleted {len(ids)} students.")


def render():
    st.title("Manage data")
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    df = db.load_students()
    upload, add, edit, delete = st.tabs(["Upload file", "Add student", "Edit", "Delete"])
    with upload:
        upload_tab()
    with add:
        add_tab()
    with edit:
        edit_tab(df)
    with delete:
        delete_tab(df)