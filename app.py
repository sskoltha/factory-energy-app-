from pathlib import Path

import pandas as pd
import streamlit as st


# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="Factory Energy Optimizer",
    page_icon="⚙️",
    layout="wide",
)


# ------------------------------------------------------------
# Import the optimization function
# ------------------------------------------------------------
try:
    from optimizer import optimize_energy
except Exception as error:
    st.error(
        "Could not import the optimization function. "
        "Check that optimizer.py exists and defines "
        "optimize_energy(intervals, jobs)."
    )
    st.exception(error)
    st.stop()


APP_DIRECTORY = Path(__file__).resolve().parent
DATA_DIRECTORY = APP_DIRECTORY / "data"


# ------------------------------------------------------------
# Input validation
# ------------------------------------------------------------
def validate_input_data(intervals, jobs):
    """Validate required columns and parse timestamps."""

    required_interval_columns = {
        "timestamp",
        "base_load_kw",
        "tariff_per_kwh_synthetic",
    }

    required_job_columns = {
        "job_id",
        "machine_id",
        "release_ts",
        "deadline_ts",
        "duration_slots",
        "power_kw",
        "output_units",
        "baseline_start_ts",
    }

    missing_intervals = (
        required_interval_columns - set(intervals.columns)
    )
    missing_jobs = required_job_columns - set(jobs.columns)

    if missing_intervals:
        raise ValueError(
            "intervals.csv is missing columns: "
            + ", ".join(sorted(missing_intervals))
        )

    if missing_jobs:
        raise ValueError(
            "jobs.csv is missing columns: "
            + ", ".join(sorted(missing_jobs))
        )

    if intervals.empty or jobs.empty:
        raise ValueError("Neither input file may be empty.")

    intervals = intervals.copy()
    jobs = jobs.copy()

    intervals["timestamp"] = pd.to_datetime(
        intervals["timestamp"],
        errors="raise",
    )

    for column in [
        "release_ts",
        "deadline_ts",
        "baseline_start_ts",
    ]:
        jobs[column] = pd.to_datetime(
            jobs[column],
            errors="raise",
        )

    for column in [
        "base_load_kw",
        "tariff_per_kwh_synthetic",
    ]:
        intervals[column] = pd.to_numeric(
            intervals[column],
            errors="raise",
        )

    for column in [
        "duration_slots",
        "power_kw",
        "output_units",
    ]:
        jobs[column] = pd.to_numeric(
            jobs[column],
            errors="raise",
        )

    if intervals[
        list(required_interval_columns)
    ].isna().any().any():
        raise ValueError(
            "Required interval columns contain missing values."
        )

    if jobs[
        list(required_job_columns)
    ].isna().any().any():
        raise ValueError(
            "Required job columns contain missing values."
        )

    if intervals["timestamp"].duplicated().any():
        raise ValueError("Interval timestamps must be unique.")

    if jobs["job_id"].duplicated().any():
        raise ValueError("Job IDs must be unique.")

    if (
        (jobs["duration_slots"] <= 0)
        | (jobs["duration_slots"] % 1 != 0)
    ).any():
        raise ValueError(
            "duration_slots must contain positive whole numbers."
        )

    if (jobs["power_kw"] < 0).any():
        raise ValueError("power_kw cannot be negative.")

    if (jobs["deadline_ts"] <= jobs["release_ts"]).any():
        raise ValueError(
            "Every deadline must be later than its release time."
        )

    intervals = (
        intervals.sort_values("timestamp")
        .reset_index(drop=True)
    )

    if len(intervals) > 1:
        gaps = intervals["timestamp"].diff().dropna()

        if not gaps.eq(pd.Timedelta(minutes=15)).all():
            raise ValueError(
                "Interval data must have continuous "
                "15-minute timestamps."
            )

    jobs = jobs.reset_index(drop=True)

    return intervals, jobs


def validate_result(result):
    """Check the expected output structure of the optimizer."""

    if not isinstance(result, dict):
        raise ValueError(
            "The optimizer must return a dictionary."
        )

    for key in ["schedule", "baseline", "optimized"]:
        if key not in result:
            raise ValueError(
                f"Optimizer output is missing '{key}'."
            )

    if not isinstance(result["schedule"], pd.DataFrame):
        raise ValueError(
            "The returned schedule must be a pandas DataFrame."
        )

    required_metrics = [
        "total_cost",
        "total_energy_kwh",
        "peak_demand_kw",
    ]

    for schedule_name in ["baseline", "optimized"]:
        for metric in required_metrics:
            if metric not in result[schedule_name]:
                raise ValueError(
                    f"Optimizer output '{schedule_name}' "
                    f"is missing '{metric}'."
                )


# ------------------------------------------------------------
# Session state
# ------------------------------------------------------------
if "optimization_result" not in st.session_state:
    st.session_state.optimization_result = None

if "run_source" not in st.session_state:
    st.session_state.run_source = None


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.title("Factory Energy Optimizer")

st.write(
    "Optimize production-job start times to minimize "
    "electricity cost while respecting job deadlines "
    "and machine availability."
)

st.caption(
    "The scheduling model uses 15-minute intervals. "
    "Displayed cost values use the currency of your tariff."
)


# ------------------------------------------------------------
# Inputs and run button
# ------------------------------------------------------------
with st.form("optimization_form"):
    data_source = st.radio(
        "Choose the input data",
        options=[
            "Use demonstration data",
            "Upload CSV files",
        ],
    )

    col1, col2 = st.columns(2)

    with col1:
        interval_file = st.file_uploader(
            "Upload intervals.csv",
            type=["csv"],
        )

    with col2:
        job_file = st.file_uploader(
            "Upload jobs.csv",
            type=["csv"],
        )

    st.caption(
        "Uploaded files are used only when "
        "'Upload CSV files' is selected."
    )

    submitted = st.form_submit_button(
        "Run optimization",
        type="primary",
    )


# ------------------------------------------------------------
# Run optimization only after submission
# ------------------------------------------------------------
if submitted:
    # Remove old results before starting a new run.
    st.session_state.optimization_result = None
    st.session_state.run_source = None

    try:
        if data_source == "Use demonstration data":
            interval_path = DATA_DIRECTORY / "intervals.csv"
            job_path = DATA_DIRECTORY / "jobs.csv"

            if not interval_path.exists():
                raise FileNotFoundError(
                    "Demo file data/intervals.csv was not found."
                )

            if not job_path.exists():
                raise FileNotFoundError(
                    "Demo file data/jobs.csv was not found."
                )

            intervals = pd.read_csv(interval_path)
            jobs = pd.read_csv(job_path)

        else:
            if interval_file is None or job_file is None:
                raise ValueError(
                    "Please upload both intervals.csv "
                    "and jobs.csv."
                )

            intervals = pd.read_csv(interval_file)
            jobs = pd.read_csv(job_file)

        intervals, jobs = validate_input_data(
            intervals,
            jobs,
        )

        with st.spinner(
            "Solving the scheduling optimization..."
        ):
            result = optimize_energy(intervals, jobs)
            validate_result(result)

        st.session_state.optimization_result = result
        st.session_state.run_source = data_source

        st.success("Optimization completed successfully.")

    except Exception as error:
        st.error(f"Optimization failed: {error}")


# ------------------------------------------------------------
# Display results
# ------------------------------------------------------------
result = st.session_state.optimization_result

if result is None:
    st.info(
        "Choose your data source and click "
        "'Run optimization' to display results."
    )

else:
    baseline = result["baseline"]
    optimized = result["optimized"]
    schedule = result["schedule"]

    baseline_cost = float(baseline["total_cost"])
    optimized_cost = float(optimized["total_cost"])
    cost_saving = baseline_cost - optimized_cost

    saving_percent = (
        cost_saving / baseline_cost * 100
        if baseline_cost > 0
        else None
    )

    st.subheader("Optimization results")

    st.caption(
        "Results from the most recent successful run: "
        f"{st.session_state.run_source}."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Baseline cost",
        f"{baseline_cost:,.2f}",
    )

    col2.metric(
        "Optimized cost",
        f"{optimized_cost:,.2f}",
    )

    col3.metric(
        "Cost saving",
        f"{cost_saving:,.2f}",
    )

    if saving_percent is not None:
        st.write(
            f"**Cost reduction:** {saving_percent:.2f}%"
        )

    if cost_saving < -0.01:
        st.warning(
            "The optimized schedule costs more than the "
            "baseline. Check whether the baseline satisfies "
            "the same constraints and whether both schedules "
            "are evaluated consistently."
        )

    summary_tab, schedule_tab, explanation_tab = st.tabs(
        [
            "Summary and graphs",
            "Job schedule",
            "Model explanation",
        ]
    )

    with summary_tab:
        st.subheader("Electricity cost comparison")

        cost_chart = pd.DataFrame(
            {
                "Schedule": ["Baseline", "Optimized"],
                "Total cost": [
                    baseline_cost,
                    optimized_cost,
                ],
            }
        ).set_index("Schedule")

        st.bar_chart(cost_chart)

        st.subheader("Performance comparison")

        comparison = pd.DataFrame(
            {
                "Metric": [
                    "Electricity cost",
                    "Total energy (kWh)",
                    "Peak demand (kW)",
                ],
                "Baseline": [
                    baseline_cost,
                    float(baseline["total_energy_kwh"]),
                    float(baseline["peak_demand_kw"]),
                ],
                "Optimized": [
                    optimized_cost,
                    float(optimized["total_energy_kwh"]),
                    float(optimized["peak_demand_kw"]),
                ],
            }
        )

        st.dataframe(
            comparison,
            hide_index=True,
            use_container_width=True,
        )

        st.subheader("Peak demand comparison")

        peak_chart = pd.DataFrame(
            {
                "Schedule": ["Baseline", "Optimized"],
                "Peak demand (kW)": [
                    float(baseline["peak_demand_kw"]),
                    float(optimized["peak_demand_kw"]),
                ],
            }
        ).set_index("Schedule")

        st.bar_chart(peak_chart)

        st.download_button(
            label="Download results summary",
            data=comparison.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="optimization_summary.csv",
            mime="text/csv",
            key="download_summary",
        )

    with schedule_tab:
        st.subheader("Optimized production schedule")

        st.dataframe(
            schedule,
            hide_index=True,
            use_container_width=True,
        )

        st.download_button(
            label="Download optimized schedule",
            data=schedule.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="optimized_schedule.csv",
            mime="text/csv",
            key="download_schedule",
        )

    with explanation_tab:
        st.markdown(
            """
### Objective
Minimize the electricity cost of all scheduled jobs
using the tariff for each 15-minute interval.

### Constraints
- Every job must run exactly once.
- Each job starts at or after its release time.
- Each job finishes by its deadline.
- Jobs on the same machine cannot overlap.
- Each job runs continuously for its fixed duration.
- All scheduled jobs retain their specified output.

### Interpretation
- Job energy is power in kW × duration in hours.
- With fixed power and duration, rescheduling does not
  reduce total job energy.
- Cost savings depend on time-varying tariffs.
- Peak demand may increase because this model minimizes
  energy cost, not peak demand.
- Synthetic input data produces demonstration results,
  not verified factory savings.
"""
        )
