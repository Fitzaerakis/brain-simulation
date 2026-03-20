"""
Interactive Brain Development Simulation
Allows user to select timeframes, exposure scenarios, and visualize results dynamically
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from mpl_toolkits.mplot3d import Axes3D
import json
from brain_simulation import BrainDevelopmentSimulation
from typing import Dict, List, Tuple

class InteractiveBrainSimulator:
    """Interactive interface for brain development simulation"""
    
    SCENARIOS = {
        'Control': [],
        'Single Early (t=20)': [(20, 5, 0.6)],
        'Single Mid (t=50)': [(50, 5, 0.6)],
        'Single Late (t=70)': [(70, 5, 0.6)],
        'Dual Exposure': [(30, 4, 0.5), (65, 4, 0.5)],
        'Triple Exposure': [(20, 3, 0.5), (50, 3, 0.5), (80, 3, 0.5)],
        'Intense Single': [(50, 5, 0.9)],
        'Prolonged Exposure': [(40, 15, 0.4)],
    }
    
    TIMEFRAMES = [50, 100, 150, 200]
    
    def __init__(self):
        self.current_scenario = 'Control'
        self.current_timeframe = 100
        self.current_simulation = None
        self.num_neurons = 100
    
    def create_simulation(self, scenario: str, timeframe: int, num_neurons: int = 100) -> BrainDevelopmentSimulation:
        """Create and run a simulation with user parameters"""
        print(f"Creating simulation: {scenario}, Timeframe: {timeframe}, Neurons: {num_neurons}")
        
        sim = BrainDevelopmentSimulation(num_neurons=num_neurons, timeframe=timeframe)
        
        # Add anesthesia exposures based on scenario
        exposures = self.SCENARIOS.get(scenario, [])
        for timestep, duration, intensity in exposures:
            sim.add_anesthesia_exposure(timestep, duration, intensity)
        
        # Run simulation
        sim.run_simulation()
        self.current_simulation = sim
        
        return sim
    
    def launch_interactive_gui(self) -> None:
        """Launch interactive GUI for simulation control"""
        
        fig = plt.figure(figsize=(16, 10))
        fig.suptitle('Interactive 3D Brain Development Simulation - Anesthesia Study', 
                     fontsize=14, fontweight='bold')
        
        # Main 3D plot
        ax_3d = fig.add_subplot(121, projection='3d')
        
        # Stats panel
        ax_stats = fig.add_subplot(222)
        ax_stats.axis('off')
        
        # Timeline plot
        ax_timeline = fig.add_subplot(224)
        
        # Create initial simulation
        sim = self.create_simulation(self.current_scenario, self.current_timeframe, self.num_neurons)
        
        def update_plots():
            """Update all plots based on current simulation"""
            # Remove colorbars from all axes
            for ax in fig.axes:
                if hasattr(ax, 'collections'):
                    for col in ax.collections:
                        if hasattr(col, 'colorbar'):
                            try:
                                col.colorbar.remove()
                            except Exception:
                                pass
            # Remove all secondary y-axes (twinx) from timeline
            axes_to_remove = [a for a in fig.axes if a is not ax_3d and a is not ax_stats and a is not ax_timeline and a is not ax_scenario and a is not ax_timeframe and a is not ax_slider]
            for extra_ax in axes_to_remove:
                try:
                    fig.delaxes(extra_ax)
                except Exception:
                    pass
            ax_3d.clear()
            ax_stats.clear()
            ax_timeline.clear()
            # Plot 3D brain
            _plot_3d_brain(ax_3d, sim, fig)
            # Plot statistics
            _plot_stats(ax_stats, sim)
            # Plot timeline
            _plot_timeline(ax_timeline, sim)
            # Restore controls if missing
            if not hasattr(update_plots, 'controls_added') or not update_plots.controls_added:
                # Re-add scenario selector
                global radio_scenario, radio_timeframe, slider_neurons
                try:
                    ax_scenario.set_visible(True)
                except Exception:
                    pass
                try:
                    ax_timeframe.set_visible(True)
                except Exception:
                    pass
                try:
                    ax_slider.set_visible(True)
                except Exception:
                    pass
                update_plots.controls_added = True
            fig.canvas.draw_idle()
        
        def on_scenario_select(label):
            nonlocal sim
            self.current_scenario = label
            sim = self.create_simulation(self.current_scenario, self.current_timeframe, self.num_neurons)
            update_plots()
        
        def on_timeframe_select(label):
            nonlocal sim
            self.current_timeframe = int(label)
            sim = self.create_simulation(self.current_scenario, self.current_timeframe, self.num_neurons)
            update_plots()
        
        def on_neuron_count_change(val):
            nonlocal sim
            self.num_neurons = int(val)
            sim = self.create_simulation(self.current_scenario, self.current_timeframe, self.num_neurons)
            update_plots()
        
        # Add scenario selector
        ax_scenario = fig.add_axes([0.02, 0.7, 0.12, 0.25])
        radio_scenario = RadioButtons(ax_scenario, list(self.SCENARIOS.keys()), active=0)
        radio_scenario.on_clicked(on_scenario_select)
        ax_scenario.set_title('Anesthesia Scenario', fontsize=10, fontweight='bold')
        
        # Add timeframe selector
        ax_timeframe = fig.add_axes([0.02, 0.4, 0.12, 0.25])
        radio_timeframe = RadioButtons(ax_timeframe, [str(t) for t in self.TIMEFRAMES], active=1)
        radio_timeframe.on_clicked(on_timeframe_select)
        ax_timeframe.set_title('Timeframe', fontsize=10, fontweight='bold')
        
        # Add neuron count slider
        ax_slider = fig.add_axes([0.02, 0.25, 0.12, 0.05])
        slider_neurons = Slider(ax_slider, 'Neurons', 50, 200, valinit=100, valstep=10)
        slider_neurons.on_changed(on_neuron_count_change)
        
        # Initial plot
        update_plots()
        
        plt.subplots_adjust(left=0.2, bottom=0.2, right=0.95, top=0.95)
        plt.show()

    def export_visualization(self, filename: str = "brain_viz.png"):
        """Export the current simulation visualization using BrainDevelopmentSimulation's built-in methods"""
        if self.current_simulation:
            self.current_simulation.create_3d_visualization(title="Interactive Brain Simulation")
            self.current_simulation.save(filename)
            print(f"Visualization exported to {filename}")
        else:
            print("No simulation to export.")

    def export_report(self, filename: str = "brain_report.txt"):
        """Export the current simulation research report"""
        if self.current_simulation:
            report = generate_research_report(self.current_scenario, self.current_simulation)
            with open(filename, 'w') as f:
                f.write(report)
            print(f"Report exported to {filename}")
        else:
            print("No simulation to export.")

def _plot_3d_brain(ax, sim: BrainDevelopmentSimulation, fig=None) -> None:
    """Plot 3D brain visualization"""
    # Plot synapses
    for synapse in sim.synapses:
        if synapse.active:
            pre_neuron = sim.neurons[synapse.pre_neuron_id]
            post_neuron = sim.neurons[synapse.post_neuron_id]
            x = [pre_neuron.position[0], post_neuron.position[0]]
            y = [pre_neuron.position[1], post_neuron.position[1]]
            z = [pre_neuron.position[2], post_neuron.position[2]]
            # Make synapse connections bolder and more visible
            color = plt.cm.YlOrRd(synapse.strength)
            ax.plot(x, y, z, color=color, alpha=0.7, linewidth=2.0, zorder=1)
    # Plot neurons
    neuron_positions = np.array([n.position for n in sim.neurons])
    neuron_colors = np.array([n.health for n in sim.neurons])
    neuron_sizes = np.array([n.soma_size * 10 for n in sim.neurons])
    scatter = ax.scatter(
        neuron_positions[:, 0],
        neuron_positions[:, 1],
        neuron_positions[:, 2],
        c=neuron_colors,
        s=neuron_sizes,
        cmap='RdYlGn',
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5,
        vmin=0,
        vmax=1
    )
    ax.set_xlabel('X (μm)')
    ax.set_ylabel('Y (μm)')
    ax.set_zlabel('Z (μm)')
    ax.set_xlim(-60, 60)
    ax.set_ylim(-60, 60)
    ax.set_zlim(-60, 60)
    ax.set_title(f'Brain Development at t={sim.current_time}', fontweight='bold')
    # Remove previous colorbars if any
    if hasattr(ax, 'collections'):
        for col in ax.collections:
            if hasattr(col, 'colorbar'):
                try:
                    col.colorbar.remove()
                except Exception:
                    pass
    # Add colorbar (only one per axis)
    if fig is not None:
        cbar = fig.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
    else:
        cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
    cbar.set_label('Neuron Health', rotation=270, labelpad=15)

def _plot_stats(ax, sim: BrainDevelopmentSimulation) -> None:
    """Plot statistics summary"""
    stats = sim.get_synapse_summary()
    
    summary_text = f"""
NEURAL DEVELOPMENT METRICS
{'='*35}

Maturation Status:
  • Avg Neuron Maturity: {stats['avg_neuron_maturity']:.1%}
  • Avg Neuron Health:   {stats['avg_neuron_health']:.1%}

Synaptogenesis:
  • Total Synapses:      {stats['total_synapses']}
  • Active Synapses:     {stats['active_synapses']}
  • Avg Strength:        {stats['avg_synapse_strength']:.2f}/1.0

Connectivity:
  • Synapses/Neuron:     {stats['avg_synapse_count_per_neuron']:.1f}

Anesthesia Events:      {len(sim.anesthesia_exposures)}
    """
    
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    ax.axis('off')

def _plot_timeline(ax, sim: BrainDevelopmentSimulation) -> None:
    """Plot development timeline"""
    history = sim.history
    # Remove previous twinx axes if any (handled in update_plots)
    # Plot main line
    line1 = ax.plot(history['time'], history['total_synapses'], 'b-', linewidth=2, label='Total Synapses')
    # Create new twinx for each update
    ax2 = ax.twinx()
    line2 = ax2.plot(history['time'], history['avg_health'], 'r-', linewidth=2, label='Avg Neuron Health')
    ax.fill_between(history['time'], history['total_synapses'], alpha=0.2, color='blue')
    # Mark anesthesia exposure periods
    for exposure in sim.anesthesia_exposures:
        ax.axvspan(exposure.timestep, exposure.timestep + exposure.duration, 
                   alpha=0.2, color='red', label='Anesthesia' if exposure == sim.anesthesia_exposures[0] else '')
    ax.set_xlabel('Time (developmental units)', fontweight='bold')
    ax.set_ylabel('Total Synapses', color='b', fontweight='bold')
    ax2.set_ylabel('Avg Neuron Health', color='r', fontweight='bold')
    ax.tick_params(axis='y', labelcolor='b')
    ax2.tick_params(axis='y', labelcolor='r')
    ax.set_title('Development Timeline', fontweight='bold')
    ax.grid(True, alpha=0.3)
    # Combined legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='upper left', fontsize=8)

def generate_research_report(scenario_name: str, sim: BrainDevelopmentSimulation) -> str:
    """Generate a detailed research report"""
    stats = sim.get_synapse_summary()
    
    report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         BRAIN DEVELOPMENT SIMULATION - RESEARCH REPORT                        ║
║         Study: How does anesthesia exposure affect synaptogenesis            ║
║         in the developing brain?                                             ║
╚══════════════════════════════════════════════════════════════════════════════╝

SCENARIO: {scenario_name}
SIMULATION DURATION: {sim.current_time} developmental time units
NUMBER OF NEURONS MODELED: {sim.num_neurons}

────────────────────────────────────────────────────────────────────────────────
1. NEURONAL MATURATION
────────────────────────────────────────────────────────────────────────────────
Average Neuronal Maturity:     {stats['avg_neuron_maturity']:.2%}
Average Neuronal Health:        {stats['avg_neuron_health']:.2%}

Interpretation:
• Neurons in this scenario reached {stats['avg_neuron_maturity']:.1%} of their expected maturity
• Overall neuronal health status: {stats['avg_neuron_health']:.1%}

────────────────────────────────────────────────────────────────────────────────
2. SYNAPTOGENESIS (SYNAPSE FORMATION AND DEVELOPMENT)
────────────────────────────────────────────────────────────────────────────────
Total Synapses Formed:          {stats['total_synapses']}
Active Synapses:                {stats['active_synapses']}
Synapse Formation Rate:         {stats['total_synapses']/sim.current_time:.2f} synapses/time unit
Average Synapse Strength:       {stats['avg_synapse_strength']:.3f} (scale: 0-1)

Connectivity Metrics:
• Synapses per Neuron:          {stats['avg_synapse_count_per_neuron']:.2f}
• Active Synapse Ratio:         {stats['active_synapses']/max(1, stats['total_synapses']):.2%}

────────────────────────────────────────────────────────────────────────────────
3. ANESTHESIA EXPOSURE DETAILS
────────────────────────────────────────────────────────────────────────────────
Number of Exposure Events:      {len(sim.anesthesia_exposures)}

Exposure Timeline:
"""
    
    for i, exposure in enumerate(sim.anesthesia_exposures, 1):
        report += f"\n  Event {i}: Starting at t={exposure.timestep}, Duration={exposure.duration}, Intensity={exposure.intensity:.1f}"
    
    report += f"""

────────────────────────────────────────────────────────────────────────────────
4. KEY FINDINGS
────────────────────────────────────────────────────────────────────────────────

Synaptogenesis Impact:
• {stats['total_synapses']} functional synapses were successfully formed
• This represents a {stats['active_synapses']/max(1, stats['total_synapses']):.1%} active connectivity rate

Neurological Health:
• Neuronal health status: {stats['avg_neuron_health']:.1%}
  - Values above 80%: Good neuronal preservation
  - Values 50-80%: Moderate anesthesia impact
  - Values below 50%: Significant neurological compromise

Developmental Trajectory:
• Average maturity: {stats['avg_neuron_maturity']:.1%} (Expected: 75-85% at simulation end)
• Connectivity density: {stats['avg_synapse_count_per_neuron']:.1f} synapses per neuron

────────────────────────────────────────────────────────────────────────────────
5. CONCLUSIONS
────────────────────────────────────────────────────────────────────────────────
This simulation models the effects of {'anesthetic' if sim.anesthesia_exposures else 'no'} exposure on developing 
neuronal networks. The results show {'reduced' if stats['avg_neuron_health'] < 0.8 else 'preserved'} synaptic 
formation and neuronal {'compromise' if stats['avg_neuron_health'] < 0.7 else 'health'}.

Recommended Next Steps:
1. Compare with control group (no anesthesia)
2. Adjust timeframe and intensity parameters
3. Analyze specific cortical regions
4. Evaluate long-term developmental consequences

────────────────────────────────────────────────────────────────────────────────
Generated by: 3D Brain Development Simulation v1.0
Report Date: {np.datetime64('today')}
╚══════════════════════════════════════════════════════════════════════════════╝
    """
    
    return report

if __name__ == "__main__":
    simulator = InteractiveBrainSimulator()
    
    print("="*80)
    print("INTERACTIVE 3D BRAIN DEVELOPMENT SIMULATOR")
    print("Research: Anesthesia Effects on Synaptogenesis in Developing Brain")
    print("="*80)
    print()
    print("Available scenarios:")
    for i, scenario in enumerate(simulator.SCENARIOS.keys(), 1):
        print(f"  {i}. {scenario}")
    print()
    
    # Launch interactive GUI
    simulator.launch_interactive_gui()
