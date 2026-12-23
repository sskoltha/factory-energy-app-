import pandas as pd
import ipywidgets as widgets

from IPython.display import display, clear_output
# from optimizer import optimize_energy

run_button = widgets.Button(
    description="Run optimization",
    button_style="success",
    icon="play",
)

output = widgets.Output()

# Keeps results available for later notebook cells.
latest_result = {}


def run_optimization(_):
    run_button.disabled = True

    try:
        with output:
            clear_output(wait=True)
            print("Running optimization...")

            intervals = pd.read_csv("intervals.csv")
            jobs = pd.read_csv("jobs.csv")

            result = optimize_energy(intervals, jobs)
            latest_result["result"] = result

            baseline = result["baseline"]
            optimized = result["optimized"]

            saving = (
                baseline["total_cost"]
                - optimized["total_cost"]
            )

            comparison = pd.DataFrame({
                "Metric": [
                    "Total cost",
                    "Total energy (kWh)",
                    "Peak demand (kW)",
                ],
                "Baseline": [
                    baseline["total_cost"],
                    baseline["total_energy_kwh"],
                    baseline["peak_demand_kw"],
                ],
                "Optimized": [
                    optimized["total_cost"],
                    optimized["total_energy_kwh"],
                    optimized["peak_demand_kw"],
                ],
            })

            clear_output(wait=True)
            print("Optimization completed.")
            print(f"Cost saving: {saving:,.2f}")

            display(comparison)
            display(result["schedule"])

    except Exception as error:
        latest_result.clear()

        with output:
            clear_output(wait=True)
            print(f"Optimization failed: {error}")

    finally:
        run_button.disabled = False


run_button.on_click(run_optimization)

display(run_button, output)
