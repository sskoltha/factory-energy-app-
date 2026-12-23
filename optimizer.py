import pandas as pd
import pyomo.environ as pyo


def optimize_energy(intervals, jobs):
    # Work on copies so the uploaded data is not modified.
    intervals = intervals.copy()
    jobs = jobs.copy()

    intervals["timestamp"] = pd.to_datetime(intervals["timestamp"])

    for column in [
        "release_ts",
        "deadline_ts",
        "baseline_start_ts",
    ]:
        jobs[column] = pd.to_datetime(jobs[column])

    intervals = (
        intervals.sort_values("timestamp")
        .reset_index(drop=True)
    )
    jobs = jobs.reset_index(drop=True)


    ###############################################################


    # -----------------------------
    # Load and validate the data
    # -----------------------------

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

    missing_intervals = required_interval_columns - set(intervals.columns)
    missing_jobs = required_job_columns - set(jobs.columns)

    # Check if required columns are in the data frame
    if missing_intervals:
        raise ValueError(f"Missing intervals.csv columns: {missing_intervals}")
    if missing_jobs:
        raise ValueError(f"Missing jobs.csv columns: {missing_jobs}")

    if jobs["job_id"].duplicated().any():
        raise ValueError("job_id values must be unique.")

    # The provided synthetic data uses 15-minute intervals.
    interval_hours = 0.25
    timestamps = intervals["timestamp"].tolist()
    number_of_slots = len(timestamps)

    # This model assumes interval records are spaced exactly 15 minutes apart.
    for i in range(1, number_of_slots):
        difference_hours = (
            timestamps[i] - timestamps[i - 1]
        ).total_seconds() / 3600
        if abs(difference_hours - interval_hours) > 1e-9:
            raise ValueError(
                "Intervals must be continuous 15-minute records for this model."
            )

    # Create a dictionary containing timestamps and their counts
    timestamp_to_slot = {
        timestamp: slot for slot, timestamp in enumerate(timestamps)
    }

    tariff = intervals["tariff_per_kwh_synthetic"].astype(float).tolist()
    base_load_kw = intervals["base_load_kw"].astype(float).tolist()


  # -----------------------------
  # Create feasible start times
  # -----------------------------
  # A candidate start is allowed if:
  # 1. It is at or after the job's release time.
  # 2. The complete job finishes by its deadline.
  # 3. All the job's running intervals exist in the interval data.

    candidates = {}
    choice_cost = {}
    occupancy = {}

    from itertools import islice

    for j, job in jobs.iterrows():
      duration = int(job["duration_slots"])
      power_kw = float(job["power_kw"])
      release = job["release_ts"]
      deadline = job["deadline_ts"]

      if duration <= 0:
          raise ValueError(f"Job {job['job_id']} has invalid duration.")

      feasible_starts = []

      for start_slot, start_time in enumerate(timestamps):
          finish_time = start_time + pd.Timedelta(
              hours=duration * interval_hours
          )

          if start_time < release or finish_time > deadline:
              continue

          occupied_slots = list(range(start_slot, start_slot + duration))

          if occupied_slots[-1] >= number_of_slots:
              continue

          feasible_starts.append(start_slot)

          # Cost of this job if it starts in this slot:
          # power (kW) × interval length (hours) × tariff ($/kWh)
          job_cost = sum(
              power_kw * interval_hours * tariff[t]
              for t in occupied_slots
          )
          choice_cost[(j, start_slot)] = job_cost

          # Record that the job occupies its machine in these time slots to prevent
          # machine overlapping .
          machine = str(job["machine_id"])
          for t in occupied_slots:
              occupancy.setdefault((machine, t), []).append((j, start_slot))

      if not feasible_starts:
          raise ValueError(
              f"No feasible start times for job {job['job_id']}. "
              "Check its release time, deadline, duration, and interval data."
          )

      candidates[j] = feasible_starts

    # FIX: Use len(jobs) instead of the hardcoded range(1)
    choices = [
        (j, start_slot)
        for j in range(len(jobs))
        for start_slot in candidates[j]
    ]

    # -----------------------------
    # Build the optimization model
    # -----------------------------
    model = pyo.ConcreteModel()

    model.JOBS = pyo.RangeSet(0, len(jobs) - 1)
    model.CHOICES = pyo.Set(dimen=2, initialize=choices)

    # x[j, s] = 1 if job j starts in interval s; otherwise 0.
    model.x = pyo.Var(model.CHOICES, domain=pyo.Binary)

    # Minimize the total cost of the flexible jobs.
    # Base load is omitted here because it is fixed and cannot be changed
    # by this scheduling model.
    model.objective = pyo.Objective(
        expr=sum(
            choice_cost[(j, s)] * model.x[j, s]
            for j, s in choices
        ),
        sense=pyo.minimize,
    )

    # Every job must be scheduled exactly once.
    def one_start_rule(m, j):
        return sum(m.x[j, s] for s in candidates[j]) == 1

    model.one_start = pyo.Constraint(
        model.JOBS,
        rule=one_start_rule,
    )

    # A machine can run at most one job at a time.
    occupancy_keys = list(occupancy.keys())
    model.OCCUPANCY = pyo.RangeSet(0, len(occupancy_keys) - 1)

    def machine_capacity_rule(m, occupancy_index):
        machine, slot = occupancy_keys[occupancy_index]
        return sum(
            m.x[j, start_slot]
            for j, start_slot in occupancy[(machine, slot)]
        ) <= 1

    model.machine_capacity = pyo.Constraint(
        model.OCCUPANCY,
        rule=machine_capacity_rule,
    )


    # -----------------------------
    # Solve the model
    # -----------------------------
    solver = pyo.SolverFactory("highs")
    if not solver.available():
        raise RuntimeError(
            "HiGHS solver is unavailable. Install it with: pip install highspy"
        )

    results = solver.solve(model, tee=False)

    if results.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError(
            "The optimizer did not find an optimal solution. "
            f"Status: {results.solver.termination_condition}"
        )

    optimized_starts = {}
    for j in range(len(jobs)):
        selected = [
            s for s in candidates[j]
            if pyo.value(model.x[j, s]) > 0.5
        ]
        if len(selected) != 1:
            raise RuntimeError(
                f"Expected exactly one selected start for job {jobs.loc[j, 'job_id']}."
            )
        optimized_starts[j] = selected[0]


    # -----------------------------
    # Evaluate baseline and optimized schedules
    # -----------------------------
    def evaluate_schedule(start_slots):
        """Calculate total load, energy, cost, and peak demand for a schedule."""
        load_kw = list(base_load_kw)

        for j, start_slot in start_slots.items():
            power_kw = float(jobs.loc[j, "power_kw"])
            duration = int(jobs.loc[j, "duration_slots"])

            for t in range(start_slot, start_slot + duration):
                load_kw[t] += power_kw

        energy_kwh = [
            load_kw[t] * interval_hours
            for t in range(number_of_slots)
        ]

        cost = sum(
            energy_kwh[t] * tariff[t]
            for t in range(number_of_slots)
        )

        return {
            "total_energy_kwh": sum(energy_kwh),
            "total_cost": cost,
            "peak_demand_kw": max(load_kw),
        }


    # The original generated schedule is the "before" schedule.
    baseline_starts = {}
    for j, job in jobs.iterrows():
        start_time = job["baseline_start_ts"]

        if start_time not in timestamp_to_slot:
            raise ValueError(
                f"Baseline start for {job['job_id']} does not align "
                "with an interval timestamp."
            )

        baseline_starts[j] = timestamp_to_slot[start_time]

    baseline_results = evaluate_schedule(baseline_starts)
    optimized_results = evaluate_schedule(optimized_starts)


    # -----------------------------
    # Save and print results
    # -----------------------------
    schedule_rows = []

    for j, job in jobs.iterrows():
        optimized_start_slot = optimized_starts[j]

        schedule_rows.append({
            "job_id": job["job_id"],
            "machine_id": job["machine_id"],
            "baseline_start_ts": job["baseline_start_ts"],
            "optimized_start_ts": timestamps[optimized_start_slot],
            "duration_slots": int(job["duration_slots"]),
            "power_kw": float(job["power_kw"]),
            "output_units": int(job["output_units"]),
        })

    schedule = pd.DataFrame(schedule_rows)

    return {
        "schedule": schedule,
        "baseline": baseline_results,
        "optimized": optimized_results,
    }

   
