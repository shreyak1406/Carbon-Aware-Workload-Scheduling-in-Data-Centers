"""
Carbon-Aware Scheduling Advisor (Phase 4 data product)
Run:  streamlit run app.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

import core

st.set_page_config(page_title="Carbon-Aware Scheduling Advisor", page_icon="🌱", layout="wide")


@st.cache_resource(show_spinner="Loading models (the first run trains them, about a minute)...")
def get_models():
    return core.load_models()


@st.cache_data
def get_dataset():
    return core.load_dataset()


@st.cache_data(show_spinner="Training XGBoost with your settings...")
def try_xgb(n_trees, depth, rate):
    return core.quick_train_xgb(n_trees, depth, rate)


models, info = get_models()
data = get_dataset()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🌱 Scheduling Advisor")
model_name = st.sidebar.selectbox("Prediction model", core.MODEL_NAMES,
                                  help="XGBoost was the best model in Phase 2.")
model = models[model_name]
mae = info["models"][model_name]["MAE"]
st.sidebar.caption(f"Typical error of this model: about ±{mae:.1f} kg of carbon per job "
                   f"(R² {info['models'][model_name]['R2']:.2f}).")
st.sidebar.markdown("**How to use it**\n1. *Predict*: describe one job and compare regions.\n"
                    "2. *Upload data*: score a whole file of jobs.\n"
                    "3. *Explore*: filter and chart the results.\n"
                    "4. *Models*: see how the models were built.")

st.title("Carbon-Aware Workload Scheduling Advisor")
st.write("Estimate how much carbon a data center job will produce, and find where to run it "
         "to emit less. Predictions use only information known **before** the job runs "
         "(no measured power and no billing cost).")

tab1, tab2, tab3, tab4 = st.tabs(["1. Predict one job", "2. Upload your data", "3. Explore", "4. Models"])

# ------------------------------------------------------------------ tab 1: predict one job
with tab1:
    st.subheader("Describe your job")
    med = data[core.NUM_COLS].median()
    c1, c2, c3 = st.columns(3)
    with c1:
        server = st.selectbox("Server type", ["Compute", "Edge", "GPU", "Storage"], index=0)
        cooling = st.selectbox("Cooling type", ["Air", "Hybrid", "Liquid"])
        eff = st.selectbox("Energy efficiency class", ["High", "Medium", "Low"], index=1)
    with c2:
        workload = st.slider("Workload intensity", 0.10, 1.00, float(round(med["workload_intensity"], 2)), 0.01)
        cpu = st.slider("Expected CPU utilization (%)", 0.0, 100.0, float(round(med["cpu_utilization"], 1)), 0.5)
        mem = st.slider("Expected memory utilization (%)", 0.0, 100.0, float(round(med["memory_utilization"], 1)), 0.5)
    with c3:
        net = st.slider("Network throughput (Gbps)", 0.0, 60.0, float(round(med["network_throughput_gbps"], 1)), 0.5)
        temp = st.slider("Inlet temperature (°C)", 10.0, 40.0, float(round(med["inlet_temperature_c"], 1)), 0.5)
        cool_eff = st.slider("Cooling efficiency", 0.5, 1.0, float(round(med["cooling_efficiency"], 2)), 0.01)
        pue = st.slider("PUE", 1.0, 2.0, float(round(med["pue"], 2)), 0.01)

    job = {"server_type": server, "cooling_type": cooling, "energy_efficiency_class": eff,
           "workload_intensity": workload, "cpu_utilization": cpu, "memory_utilization": mem,
           "network_throughput_gbps": net, "inlet_temperature_c": temp,
           "cooling_efficiency": cool_eff, "pue": pue}
    grid = core.scenario_grid(model, job)

    best = grid.loc[grid["Predicted carbon (kg)"].idxmin()]
    worst = grid.loc[grid["Predicted carbon (kg)"].idxmax()]
    saving = worst["Predicted carbon (kg)"] - best["Predicted carbon (kg)"]
    pct = 100 * saving / worst["Predicted carbon (kg)"] if worst["Predicted carbon (kg)"] > 0 else 0

    st.subheader("Where should this job run?")
    m1, m2, m3 = st.columns(3)
    m1.metric("Lowest predicted carbon", f"{best['Predicted carbon (kg)']:.1f} kg",
              f"{best['Region']} · {best['Time of day']}", delta_color="off")
    m2.metric("Highest predicted carbon", f"{worst['Predicted carbon (kg)']:.1f} kg",
              f"{worst['Region']} · {worst['Time of day']}", delta_color="off")
    m3.metric("Possible saving", f"{saving:.1f} kg", f"-{pct:.0f}%")

    best_region_rows = grid[grid["Region"] == best["Region"]]["Predicted carbon (kg)"]
    time_spread = best_region_rows.max() - best_region_rows.min()
    st.success(f"**Recommendation:** run this job in **{best['Region']}**. Compared with the worst option "
               f"({worst['Region']}) it is predicted to emit about {saving:.1f} kg less ({pct:.0f}%). "
               f"Inside {best['Region']}, changing the time of day moves the prediction by only "
               f"{time_spread:.1f} kg, so time of day is a minor tie-breaker.")

    fig = px.bar(grid, x="Region", y="Predicted carbon (kg)", color="Time of day", barmode="group",
                 category_orders={"Region": core.REGIONS, "Time of day": core.TIMES},
                 title="Predicted carbon for this job by region and time of day")
    st.plotly_chart(fig)

    pivot = grid.pivot(index="Region", columns="Time of day", values="Predicted carbon (kg)")
    pivot = pivot.reindex(index=core.REGIONS, columns=core.TIMES)
    st.plotly_chart(px.imshow(pivot, text_auto=".1f", color_continuous_scale="YlOrRd", aspect="auto",
                              title="Heatmap (kg of carbon)"))

    with st.expander("Compare the three models for the recommended option"):
        pick = {**job, "datacenter_region": best["Region"], "time_of_day": best["Time of day"]}
        rows = [{"Model": n, "Predicted carbon (kg)": round(float(core.predict(m, pd.DataFrame([pick]))[0]), 2)}
                for n, m in models.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.caption("Notes: the model predicts carbon only from the details above. 'Unknown' is the region label "
               "used for records where the dataset's region was NA or missing; it is not a place. CPU, memory "
               "and network values are what you *expect* the job to use. Predictions come from observed data, "
               "not an experiment, and ignore latency, data rules and capacity.")

# ------------------------------------------------------------------ tab 2: upload your data
with tab2:
    st.subheader("Score your own file of jobs")
    st.write("Upload a CSV with these columns: `" + "`, `".join(core.FEATURES) + "`. "
             "Add `carbon_emission_kg` too if you have it, and the app will measure how accurate the predictions are.")
    sample = (core.BASE / "data" / "sample_upload.csv").read_bytes() if (core.BASE / "data" / "sample_upload.csv").exists() else None
    if sample:
        st.download_button("Download a sample file", sample, "sample_upload.csv", "text/csv")

    up = st.file_uploader("Upload a CSV file", type="csv")
    if up is not None:
        try:
            raw = pd.read_csv(up)
        except Exception as e:                       # not a readable CSV
            raw = None
            st.error(f"Could not read the file as CSV: {e}")
        if raw is not None:
            clean, errors, warns = core.check_upload(raw)
            for e in errors:
                st.error(e)
            for w in warns:
                st.warning(w)
            if clean is not None:
                clean["predicted_carbon_kg"] = core.predict(model, clean).round(3)
                st.session_state["upload_result"] = clean
                st.success(f"Scored {len(clean):,} jobs with the {model_name} model.")
    elif "upload_result" in st.session_state:
        st.info("Showing your last uploaded file.")

    res = st.session_state.get("upload_result")
    if res is not None:
        k1, k2, k3 = st.columns(3)
        k1.metric("Jobs", f"{len(res):,}")
        k2.metric("Total predicted carbon", f"{res['predicted_carbon_kg'].sum():,.0f} kg")
        k3.metric("Average per job", f"{res['predicted_carbon_kg'].mean():.1f} kg")

        if core.TARGET in res.columns:
            s = core.score(res[core.TARGET], res["predicted_carbon_kg"])
            st.markdown("**Accuracy on your file** (your actual carbon vs the prediction)")
            a1, a2, a3 = st.columns(3)
            a1.metric("RMSE", f"{s['RMSE']:.2f} kg")
            a2.metric("MAE", f"{s['MAE']:.2f} kg")
            a3.metric("R²", f"{s['R2']:.3f}")
            fig = px.scatter(res, x=core.TARGET, y="predicted_carbon_kg", color="datacenter_region",
                             opacity=0.6, title="Actual vs predicted carbon")
            top = float(max(res[core.TARGET].max(), res["predicted_carbon_kg"].max()))
            fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line=dict(dash="dash", color="red"))
            st.plotly_chart(fig)

        by_region = res.groupby("datacenter_region")["predicted_carbon_kg"].mean().reset_index()
        st.plotly_chart(px.bar(by_region, x="datacenter_region", y="predicted_carbon_kg",
                               labels={"datacenter_region": "Region", "predicted_carbon_kg": "Average predicted carbon (kg)"},
                               title="Average predicted carbon per job, by region"))

        st.markdown("**What if all these jobs ran in one region?**")
        target_region = st.selectbox("Move every job to", core.REGIONS, index=1)
        moved = res.copy()
        moved["datacenter_region"] = target_region
        new_total = float(core.predict(model, moved).sum())
        old_total = float(res["predicted_carbon_kg"].sum())
        change = old_total - new_total
        st.metric(f"Total predicted carbon if run in {target_region}", f"{new_total:,.0f} kg",
                  f"{-change:,.0f} kg ({-100 * change / old_total:.0f}%)" if old_total else None,
                  delta_color="inverse")

        st.markdown("**Your scored jobs**")
        pick = st.multiselect("Filter by region", sorted(res["datacenter_region"].unique()),
                              default=sorted(res["datacenter_region"].unique()))
        show = res[res["datacenter_region"].isin(pick)]
        st.dataframe(show, hide_index=True)
        st.download_button("Download predictions (CSV)", show.to_csv(index=False).encode(),
                           "predictions.csv", "text/csv")

# ------------------------------------------------------------------ tab 3: explore
with tab3:
    st.subheader("Explore the data")
    source = "Built-in dataset (10,000 records)"
    if "upload_result" in st.session_state:
        source = st.radio("Data to explore", [source, "My uploaded data (predicted carbon)"], horizontal=True)
    if source.startswith("My"):
        df, value = st.session_state["upload_result"], "predicted_carbon_kg"
        label = "Predicted carbon (kg)"
    else:
        df, value = data, core.TARGET
        label = "Carbon emission (kg)"

    f1, f2, f3, f4 = st.columns(4)
    regions = f1.multiselect("Region", sorted(df["datacenter_region"].unique()), default=sorted(df["datacenter_region"].unique()))
    servers = f2.multiselect("Server type", sorted(df["server_type"].unique()), default=sorted(df["server_type"].unique()))
    times = f3.multiselect("Time of day", core.TIMES, default=core.TIMES)
    wl = f4.slider("Workload intensity", float(df["workload_intensity"].min()), float(df["workload_intensity"].max()),
                   (float(df["workload_intensity"].min()), float(df["workload_intensity"].max())))
    sub = df[df["datacenter_region"].isin(regions) & df["server_type"].isin(servers) & df["time_of_day"].isin(times)
             & df["workload_intensity"].between(*wl)]

    if sub.empty:
        st.warning("No records match these filters.")
    else:
        e1, e2, e3 = st.columns(3)
        e1.metric("Records", f"{len(sub):,}")
        e2.metric("Average carbon", f"{sub[value].mean():.1f} kg")
        e3.metric("Highest", f"{sub[value].max():.1f} kg")

        left, right = st.columns(2)
        with left:
            g = sub.groupby(["datacenter_region", "server_type"])[value].mean().reset_index()
            st.plotly_chart(px.bar(g, x="datacenter_region", y=value, color="server_type", barmode="group",
                                   labels={"datacenter_region": "Region", value: label},
                                   title="Average carbon by region and server type"))
        with right:
            heat = sub.pivot_table(index="datacenter_region", columns="time_of_day", values=value, aggfunc="mean")
            st.plotly_chart(px.imshow(heat, text_auto=".1f", color_continuous_scale="YlOrRd", aspect="auto",
                                      title="Average carbon: region × time of day"))
        st.plotly_chart(px.scatter(sub.sample(min(len(sub), 3000), random_state=1), x="workload_intensity", y=value,
                                   color="server_type", opacity=0.5, labels={value: label},
                                   title="Workload intensity vs carbon"))
        st.caption("Reading the charts: region and server type change carbon a lot; time of day barely does.")

# ------------------------------------------------------------------ tab 4: models
with tab4:
    st.subheader("How the models were built")
    st.write("The app uses the three models from Phase 2, trained on the same 8,000 records and tested on the same "
             "2,000 records (random seed 42). Measured power and compute cost are left out because a scheduler "
             "would not know them before a job runs.")
    rows = []
    for n in core.MODEL_NAMES:
        r, p2 = info["models"][n], core.PHASE2_RESULTS[n]
        rows.append({"Model": n, "RMSE (kg)": round(r["RMSE"], 3), "MAE (kg)": round(r["MAE"], 3), "R²": round(r["R2"], 3),
                     "Phase 2 RMSE": p2["RMSE"], "Phase 2 R²": p2["R2"], "Settings": info["settings"][n]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.markdown("**What drives the predictions (XGBoost)**")
    imp = pd.DataFrame({"Feature": list(info["importance"]), "Error increase when shuffled (kg)": list(info["importance"].values())})
    imp = imp.sort_values("Error increase when shuffled (kg)")
    st.plotly_chart(px.bar(imp, x="Error increase when shuffled (kg)", y="Feature", orientation="h",
                           title="Permutation importance on the test set"))
    st.caption("Region and server type matter most. Time of day, cooling type and PUE add almost nothing once those are known.")

    with st.expander("Try your own XGBoost settings"):
        t1, t2, t3 = st.columns(3)
        n_trees = t1.slider("Number of trees", 50, 600, 400, 50)
        depth = t2.slider("Tree depth", 2, 8, 3)
        rate = t3.select_slider("Learning rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3], value=0.03)
        if st.button("Train with these settings"):
            r = try_xgb(n_trees, depth, rate)
            base = info["models"]["XGBoost"]
            x1, x2, x3 = st.columns(3)
            x1.metric("RMSE", f"{r['RMSE']:.3f} kg", f"{r['RMSE'] - base['RMSE']:+.3f} vs tuned", delta_color="inverse")
            x2.metric("MAE", f"{r['MAE']:.3f} kg", f"{r['MAE'] - base['MAE']:+.3f} vs tuned", delta_color="inverse")
            x3.metric("R²", f"{r['R2']:.3f}", f"{r['R2'] - base['R2']:+.3f} vs tuned")

    st.markdown("**Limits to keep in mind**")
    st.markdown("- The dataset has no real grid carbon-intensity values, and 39.9% of regions are labelled Unknown.\n"
                "- All models under-predict the very highest-emission jobs.\n"
                "- Accuracy is about R² 0.68: good for ranking placement options, not for exact per-job accounting.")
