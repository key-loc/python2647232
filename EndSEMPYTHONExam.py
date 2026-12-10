import io
import os
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATH = os.path.join(BASE_DIR, "StudentPerformanceFactors.csv")
DB_PATH = os.path.join(BASE_DIR, "student_performance.db")


st.set_page_config(page_title="Student Performance Dashboard", layout="wide")



# PART 1: load, inspect, clean, analyse

def load_data(file_path):
    if not os.path.exists(file_path):
        return None
    return pd.read_csv(file_path)


def categorize_performance(score):
    if score >= 90:
        return "Excellent"
    elif score >= 60:
       
        return "Good"
    return "Needs Improvement"


@st.cache_data
def prepare_data():
    data = load_data(FILE_PATH)
    if data is None:
        return None

    info_buffer = io.StringIO()
    data.info(buf=info_buffer)
    missing = data.isnull().sum()

    
    print("First 10 records:")
    print(data.head(10))
    print(info_buffer.getvalue())
    print("Missing values in each column:")
    print(missing)



    clean = data.copy()
    for column in clean.columns[clean.isnull().any()]:
        clean[column] = clean[column].fillna(clean[column].mode()[0])

    scores = clean["Exam_Score"].to_numpy()
    hours = clean["Hours_Studied"].to_numpy()
    results = {
        "Mean exam score": float(np.mean(scores)),
        "Median exam score": float(np.median(scores)),
        "Standard deviation of exam score": float(np.std(scores)),
        "Minimum hours studied": float(np.min(hours)),
        "Maximum hours studied": float(np.max(hours)),
        "Students scoring above 80": int(np.sum(scores > 80)),
    }
    for name, value in results.items():
        print(f"{name}: {value}")


    clean["study_efficiency"] = (
        clean["Exam_Score"] / clean["Hours_Studied"].replace(0, np.nan) #avoid division by zero
    ).round(2)
    clean["performance_category"] = clean["Exam_Score"].apply(categorize_performance)

    return {
        "raw": data,
        "clean": clean,
        "info": info_buffer.getvalue(),
        "missing": missing,
        "results": results,
    }



# PART 3 helpers: SQLite with parameterized queries

def db_query(sql, params=()):
    conn = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()


def db_execute(sql, params=()):
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        conn.commit()
        return cur.rowcount, cur.lastrowid
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_database(df):
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
    
        cur.execute(
            """CREATE TABLE IF NOT EXISTS students (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   gender TEXT NOT NULL,
                   age INTEGER,
                   hours_studied REAL,
                   attendance REAL,
                   exam_score REAL)"""
        )
        
        cur.execute("SELECT COUNT(*) FROM students")
        if cur.fetchone()[0] == 0:
            rows = [
                (g, None, float(h), float(a), float(s))
                for g, h, a, s in zip(
                    df["Gender"], df["Hours_Studied"], df["Attendance"], df["Exam_Score"]
                )
            ]
            cur.executemany(
                "INSERT INTO students (gender, age, hours_studied, attendance, exam_score) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_student(student_id):
    found = db_query("SELECT * FROM students WHERE id = ?", (int(student_id),))
    return found.iloc[0] if not found.empty else None


def show_figure(fig):
    st.pyplot(fig)
    plt.close(fig)

#-

loaded = prepare_data()
if loaded is None:
    st.error(f"File not found: {FILE_PATH}. Keep the csv in the same folder as this script.")
    st.stop()

df = loaded["clean"]
init_database(df)

st.title("Student Performance Dashboard")

with st.expander("Part 1: dataset inspection and analysis results"):
    st.write("First 10 records")
    st.dataframe(loaded["raw"].head(10))
    st.write("Dataset information")
    st.text(loaded["info"])
    st.write("Missing values in each column (before cleaning)")
    st.dataframe(loaded["missing"].rename("missing"))
    st.write("NumPy results")
    st.table(pd.Series(loaded["results"], name="value").round(2))
    st.write("Cleaned data with study_efficiency and performance_category")
    st.dataframe(df.head(10))

tab_dash, tab_db = st.tabs(["Dashboard", "Student records (SQLite)"])


# PART 2: dashboard

with tab_dash:
    st.subheader("Student Statistics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Average exam score", f"{df['Exam_Score'].mean():.2f}")
    c2.metric("Average attendance", f"{df['Attendance'].mean():.2f}")
    c3.metric("Average study hours", f"{df['Hours_Studied'].mean():.2f}")

    st.sidebar.header("Filters")
    levels = ["Low", "Medium", "High"]
    filter_columns = {
        "Gender": "Gender",
        "Parental involvement": "Parental_Involvement",
        "Access to resources": "Access_to_Resources",
        "Motivation level": "Motivation_Level",
    }
    mask = pd.Series(True, index=df.index)
    for label, column in filter_columns.items():
        values = df[column].unique().tolist()
        options = sorted(values) if column == "Gender" else [v for v in levels if v in values]
        choice = st.sidebar.selectbox(label, ["All"] + options)
        if choice != "All":
            mask &= df[column] == choice
    filtered = df[mask]

    st.write(f"Students matching the filters: {len(filtered)}")

    if filtered.empty:
        st.warning("No students match these filters. Choose different options.")
    else:
        left, right = st.columns(2)

        with left:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            avg_by_gender = filtered.groupby("Gender")["Exam_Score"].mean()
            ax.bar(avg_by_gender.index, avg_by_gender.values, color="steelblue")
            ax.set_title("Average exam score by gender")
            ax.set_xlabel("Gender")
            ax.set_ylabel("Average exam score")
            show_figure(fig)

        with right:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            category_counts = filtered["performance_category"].value_counts()
            ax.pie(category_counts.values, labels=category_counts.index, autopct="%1.1f%%")
            ax.set_title("Students by performance category")
            show_figure(fig)

        left, right = st.columns(2)

        with left:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.hist(filtered["Exam_Score"], bins=20, color="orange", edgecolor="black")
            ax.set_title("Distribution of exam scores")
            ax.set_xlabel("Exam score")
            ax.set_ylabel("Number of students")
            show_figure(fig)

        with right:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.scatter(filtered["Hours_Studied"], filtered["Exam_Score"], s=10, alpha=0.4)
            ax.set_title("Hours studied vs exam score")
            ax.set_xlabel("Hours studied")
            ax.set_ylabel("Exam score")
            show_figure(fig)

        st.subheader("Average exam score by group")
        t1, t2, t3 = st.columns(3)
        for box, (label, column) in zip(
            (t1, t2, t3),
            [("Parental involvement", "Parental_Involvement"),
             ("Access to resources", "Access_to_Resources"),
             ("Motivation level", "Motivation_Level")],
        ):
            summary = filtered.groupby(column)["Exam_Score"].mean().round(2)
            summary = summary.reindex([v for v in levels if v in summary.index])
            box.write(label)
            box.dataframe(summary.rename("Average exam score"))

        st.download_button(
            "Download filtered dataset as CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="filtered_student_performance.csv",
            mime="text/csv",
        )


# PART 3: CRUD through the Streamlit GUI

with tab_db:
    total = db_query("SELECT COUNT(*) AS n FROM students")["n"][0]
    st.write(f"Students in the database: {total}")
    t_create, t_read, t_update, t_delete, t_search = st.tabs(
        ["Create", "Read", "Update", "Delete", "Search"]
    )

    with t_create:
        with st.form("add_form"):
            gender = st.selectbox("Gender", ["Male", "Female"], key="add_gender")
            age = st.number_input("Age", min_value=1, max_value=100, value=18, step=1, key="add_age")
            hours = st.number_input("Hours studied", min_value=0.0, value=10.0, key="add_hours")
            attendance = st.number_input("Attendance", min_value=0.0, max_value=100.0, value=80.0, key="add_attendance")
            score = st.number_input("Exam score", min_value=0.0, max_value=100.0, value=65.0, key="add_score")
            add_clicked = st.form_submit_button("Add record", key="add_submit")
        if add_clicked:
            _, new_id = db_execute(
                "INSERT INTO students (gender, age, hours_studied, attendance, exam_score) "
                "VALUES (?, ?, ?, ?, ?)",
                (gender, int(age), float(hours), float(attendance), float(score)),
            )
            st.success(f"Student added with ID {new_id}.")
            st.dataframe(db_query("SELECT * FROM students WHERE id = ?", (new_id,)), hide_index=True)

    with t_read:
        st.dataframe(db_query("SELECT * FROM students ORDER BY id"), hide_index=True)

    with t_update:
        update_id = st.number_input("Student ID to update", min_value=1, value=1, step=1, key="upd_id")
        record = get_student(update_id)
        if record is None:
            st.error("Record not found.")
        else:
            st.write("Edit the details below and click Update.")
            with st.form(f"update_form_{update_id}"):
                genders = ["Male", "Female"]
                gender = st.selectbox(
                    "Gender", genders,
                    index=genders.index(record["gender"]) if record["gender"] in genders else 0,
                    key=f"upd_gender_{update_id}",
                )
                age = st.number_input(
                    "Age", min_value=1, max_value=100,
                    value=int(record["age"]) if pd.notna(record["age"]) else 18,
                    step=1, key=f"upd_age_{update_id}",
                )
                hours = st.number_input(
                    "Hours studied", min_value=0.0,
                    value=float(record["hours_studied"]), key=f"upd_hours_{update_id}",
                )
                attendance = st.number_input(
                    "Attendance", min_value=0.0, max_value=100.0,
                    value=float(record["attendance"]), key=f"upd_attendance_{update_id}",
                )
            
                score = st.number_input(
                    "Exam score", min_value=0.0,
                    max_value=max(100.0, float(record["exam_score"])),
                    value=float(record["exam_score"]), key=f"upd_score_{update_id}",
                )
                update_clicked = st.form_submit_button("Update record", key="upd_submit")
            if update_clicked:
                db_execute(
                    "UPDATE students SET gender = ?, age = ?, hours_studied = ?, "
                    "attendance = ?, exam_score = ? WHERE id = ?",
                    (gender, int(age), float(hours), float(attendance), float(score), int(update_id)),
                )
                st.success("Student record updated.")
                st.dataframe(get_student(update_id).to_frame().T, hide_index=True)

    with t_delete:
        delete_id = st.number_input("Student ID to delete", min_value=1, value=1, step=1, key="del_id")
        to_delete = get_student(delete_id)
        if to_delete is None:
            st.error("Record not found.")
        else:
            st.dataframe(to_delete.to_frame().T, hide_index=True)
            confirm = st.checkbox("I confirm I want to delete this student", key="del_confirm")
            if st.button("Delete record", key="del_submit"):
                if not confirm:
                    st.warning("Tick the confirmation box first.")
                else:
                    db_execute("DELETE FROM students WHERE id = ?", (int(delete_id),))
                    st.success("Student record deleted.")

    with t_search:
        search_id = st.number_input("Student ID to search", min_value=1, value=1, step=1, key="search_id")
        found = get_student(search_id)
        if found is None:
            st.error("Record not found.")
        else:
            st.dataframe(found.to_frame().T, hide_index=True)

