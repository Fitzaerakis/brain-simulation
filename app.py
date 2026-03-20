import streamlit as st
import matplotlib.pyplot as plt
from brain_simulation import BrainDevelopmentSimulation
from interactive_simulator import InteractiveBrainSimulator, _plot_3d_brain, _plot_stats, _plot_timeline

st.set_page_config(page_title="Brain Development Simulation", layout="wide")

st.title("3D Brain Development Simulation")
st.write("Interactive simulation of brain development and anesthesia exposure effects.")

scenario_map = InteractiveBrainSimulator.SCENARIOS

scenario = st.selectbox("Choose scenario", list(scenario_map.keys()), index=0)
timeframe = st.slider("Timeframe", 50, 200, 100, 10)
num_neurons = st.slider("Number of neurons", 50, 200, 100, 10)

if st.button("Run simulation"):
    sim = BrainDevelopmentSimulation(num_neurons=num_neurons, timeframe=timeframe)

    for timestep, duration, intensity in scenario_map[scenario]:
        sim.add_anesthesia_exposure(timestep, duration, intensity)

    sim.run_simulation()
    summary = sim.get_synapse_summary()

    st.subheader("Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Synapses", summary["total_synapses"])
    c2.metric("Active Synapses", summary["active_synapses"])
    c3.metric("Avg Neuron Health", f'{summary["avg_neuron_health"]:.2%}')

    c4, c5, c6 = st.columns(3)
    c4.metric("Avg Neuron Maturity", f'{summary["avg_neuron_maturity"]:.2%}')
    c5.metric("Avg Synapse Strength", f'{summary["avg_synapse_strength"]:.3f}')
    c6.metric("Synapses / Neuron", f'{summary["avg_synapse_count_per_neuron"]:.2f}')

    st.subheader("3D Visualization")
    fig1 = plt.figure(figsize=(8, 6))
    ax1 = fig1.add_subplot(111, projection="3d")
    _plot_3d_brain(ax1, sim, fig1)
    st.pyplot(fig1)

    st.subheader("Development Timeline")
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    _plot_timeline(ax2, sim)
    st.pyplot(fig2)

    st.subheader("Statistics Panel")
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    _plot_stats(ax3, sim)
    st.pyplot(fig3)