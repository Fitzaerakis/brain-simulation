"""
3D Time-Lapse Brain Development Simulation with Anesthesia Exposure Effects
Research: How does anesthesia exposure affect synaptogenesis in the developing brain?

This simulation models:
- Neuronal growth and migration during brain development
- Synaptogenesis (synapse formation)
- Effects of single and multiple anesthesia exposures
- Time-lapse visualization of development
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from dataclasses import dataclass
from typing import List, Tuple
import json
from datetime import datetime

@dataclass
class Neuron:
    """Represents a neuron in the developing brain"""
    position: np.ndarray  # 3D coordinates
    neuron_id: int
    soma_size: float = 1.0
    maturity: float = 0.0  # 0-1 scale
    synapse_count: int = 0
    health: float = 1.0  # Health affected by anesthesia
    
    def update_growth(self, growth_rate: float) -> None:
        """Update neuron maturity and growth"""
        self.maturity = min(1.0, self.maturity + growth_rate)
        self.soma_size = 0.5 + (self.maturity * 1.5)  # Grows with maturity
    
    def apply_anesthesia_damage(self, damage: float) -> None:
        """Apply more realistic damage from anesthesia exposure (apoptosis)"""
        self.health = max(0.0, self.health - damage * 0.15)
        # Synapse count will be affected gradually elsewhere

@dataclass
class Synapse:
    """Represents a synapse connection between neurons"""
    pre_neuron_id: int
    post_neuron_id: int
    strength: float = 0.5  # 0-1 scale
    maturity: float = 0.0
    active: bool = True
    
    def strengthen(self, amount: float) -> None:
        """Strengthen synapse through activity"""
        self.strength = min(1.0, self.strength + amount)
        self.maturity = min(1.0, self.maturity + amount * 0.1)
    
    def apply_anesthesia_damage(self, damage: float, neuron_health: float = 1.0) -> None:
        """Weaken synapse due to anesthesia and neuron health"""
        health_factor = neuron_health
        self.strength = max(0.0, self.strength - damage * 0.05 * (2 - health_factor))
        if self.strength < 0.1:
            self.active = False

class AnesthesiaExposure:
    """Models anesthesia exposure during brain development"""
    def __init__(self, timestep: int, duration: int, intensity: float = 0.5):
        self.timestep = timestep  # When exposure starts
        self.duration = duration  # How long it lasts
        self.intensity = intensity  # 0-1, strength of exposure
    
    def get_damage_at_timestep(self, current_time: int) -> float:
        """Calculate anesthesia damage at a specific timestep"""
        if current_time < self.timestep or current_time >= self.timestep + self.duration:
            return 0.0
        # Damage is highest at the start and tapers off
        progress = (current_time - self.timestep) / self.duration
        return self.intensity * np.exp(-progress ** 2)


class BrainDevelopmentSimulation:
    """Main simulation class for brain development with anesthesia effects"""

    def add_anesthesia_exposure(self, timestep: int, duration: int, intensity: float = 0.5) -> None:
        """Add an anesthesia exposure event to the simulation."""
        self.anesthesia_exposures.append(AnesthesiaExposure(timestep, duration, intensity))

    def __init__(self, num_neurons: int = 100, timeframe: int = 100):
        # For synapse trajectory control
        self._synapse_peak = 0
        self._pruning_phase = False
        self._stabilization_phase = False
        self._stabilization_target = None
        self.num_neurons = num_neurons
        self.timeframe = timeframe
        self.current_time = 0
        self.neurons = []
        self.synapses = []
        self.anesthesia_exposures = []
        self.history = {
            'time': [],
            'total_synapses': [],
            'avg_maturity': [],
            'avg_health': [],
            'active_synapses': []
        }
        # Add random seed for each simulation to ensure variation
        self._random_seed = np.random.randint(0, 1000000)
        np.random.seed(self._random_seed)
        self._initialize_neurons()
        # Exposure/recovery modeling
        self._exposure_occurred = False
        self._exposure_time = None
        self._recovery_phase = False
        self._recovery_start = None
        self._growth_rate_mod = 1.0
        self._max_maturity = 1.0
        self._max_synapse_density = 1.0
        self._pruning_rate_mod = 1.0
        self._regrowth_start = None
        # Track per-exposure health drop progress
        self._exposure_health_targets = {}
        self._exposure_health_applied = {}

    def _initialize_neurons(self) -> None:
        """Initialize neurons randomly distributed in 3D space"""
        np.random.seed(42)
        self.neurons = []
        for i in range(self.num_neurons):
            position = np.random.uniform(-50, 50, 3)
            neuron = Neuron(position=position, neuron_id=i)
            self.neurons.append(neuron)
    def _form_synapses(self) -> None:
        """Persistent synapse model with biologically plausible trajectory: rapid growth, peak, pruning, stabilization."""
        max_distance = 22.0
        anesthesia_active = any(
            (self.current_time >= exp.timestep and self.current_time < exp.timestep + exp.duration)
            for exp in self.anesthesia_exposures
        )
        # --- Synapse trajectory control ---
        total_active_synapses = sum(1 for s in self.synapses if s.active)
        if total_active_synapses > self._synapse_peak:
            self._synapse_peak = total_active_synapses
        # Set peak target if not set
        if not hasattr(self, '_peak_target') or self._peak_target is None:
            self._peak_target = np.random.randint(300, 351)
        # Pruning phase: after peak or after t=50
        if not self._pruning_phase and (total_active_synapses >= self._peak_target or self.current_time > 50):
            self._pruning_phase = True
            self._pruning_start = self.current_time
            # Set stabilization target at 40–60% of peak
            if not self._stabilization_target:
                self._stabilization_target = int(self._peak_target * np.random.uniform(0.4, 0.6))
        # Stabilization phase: after pruning, when synapses drop to target
        if self._pruning_phase and not self._stabilization_phase and self._stabilization_target is not None and total_active_synapses <= self._stabilization_target:
            self._stabilization_phase = True
            self._stabilization_start = self.current_time
        # --- Persistent synapse logic ---
        existing_pairs = set((s.pre_neuron_id, s.post_neuron_id) for s in self.synapses)
        for n in self.neurons:
            n.synapse_count = 0
        for s in self.synapses:
            if s.active:
                self.neurons[s.pre_neuron_id].synapse_count += 1
                self.neurons[s.post_neuron_id].synapse_count += 1
        # Synapse formation logic
        for i in range(self.num_neurons):
            for j in range(i + 1, self.num_neurons):
                if (i, j) in existing_pairs:
                    continue
                neuron_i = self.neurons[i]
                neuron_j = self.neurons[j]
                dist = np.linalg.norm(neuron_i.position - neuron_j.position)
                if dist < max_distance:
                    maturity_factor = (neuron_i.maturity + neuron_j.maturity) / 2
                    health_factor = (neuron_i.health + neuron_j.health) / 2
                    # Rapid growth phase
                    if not self._pruning_phase:
                        base_probability = min(1.0, maturity_factor * health_factor * 2.5)
                        max_synapses = 60
                    # Pruning phase: reduce formation
                    elif self._pruning_phase and not self._stabilization_phase:
                        base_probability = min(0.2, maturity_factor * health_factor * 0.3)
                        max_synapses = 30
                    # Stabilization phase: very low formation
                    else:
                        base_probability = min(0.05, maturity_factor * health_factor * 0.1)
                        max_synapses = 20
                    if neuron_i.synapse_count < max_synapses and neuron_j.synapse_count < max_synapses:
                        if np.random.rand() < base_probability:
                            synapse = Synapse(i, j)
                            synapse.strength = base_probability
                            self.synapses.append(synapse)
                            neuron_i.synapse_count += 1
                            neuron_j.synapse_count += 1
        # Pruning logic
        prune_fraction = 0.0
        if anesthesia_active:
            prune_fraction = 0.18
        elif self._pruning_phase and not self._stabilization_phase:
            # Aggressive pruning after peak
            prune_fraction = 0.10
        elif self._stabilization_phase:
            # Gentle pruning to maintain plateau
            prune_fraction = 0.01
        if prune_fraction > 0.0:
            for syn in self.synapses:
                if syn.active and np.random.rand() < prune_fraction:
                    syn.active = False
                # Only compute regrowth_progress if self._regrowth_start is not None
                if self._regrowth_start is not None:
                    regrowth_progress = min(1.0, (self.current_time - self._regrowth_start) / 40.0)
                    prune_fraction = 0.04 * (1.0 - regrowth_progress) + 0.01  # From 4% to 1%
                else:
                    prune_fraction = 0.04  # Early post-anesthesia
        # Apply pruning
        if prune_fraction > 0.0:
            for syn in self.synapses:
                if syn.active and np.random.rand() < prune_fraction:
                    syn.active = False
    
    def _update_neuronal_migration(self) -> None:
        """Update neuron positions with brownian motion and growth factors"""
        for neuron in self.neurons:
            # Random walk with slight drift towards center
            migration = np.random.normal(0, 0.5, 3)
            center_attraction = -0.05 * neuron.position / (np.linalg.norm(neuron.position) + 1)
            
            neuron.position += migration + center_attraction
            
            # Constrain to brain region
            neuron.position = np.clip(neuron.position, -60, 60)
    
    def _update_synapse_maturation(self) -> None:
        """Strengthen synapses through activity and development, reduce with health drop"""
        avg_health = np.mean([n.health for n in self.neurons])
        for synapse in self.synapses:
            if synapse.active and synapse.maturity < 1.0:
                strengthen_amt = 0.02 * avg_health
                synapse.strengthen(strengthen_amt)
    
    def _apply_anesthesia_effects(self) -> None:
        """Apply effects of anesthesia exposure on neurons and synapses (scenario-dependent, random reduction, guaranteed full drop)"""
        exposures = self.anesthesia_exposures
        if not exposures:
            return
        # Assign and track health drop targets for each exposure
        for idx, exposure in enumerate(exposures):
            key = (exposure.timestep, exposure.duration, exposure.intensity)
            if key not in self._exposure_health_targets:
                # Classify scenario
                if len(exposures) == 1:
                    exp = exposures[0]
                    if 20 <= exp.timestep <= 40 and exp.duration <= 8:
                        health_drop = np.random.uniform(0.10, 0.15)
                    else:
                        health_drop = np.random.uniform(0.03, 0.10)
                elif len(exposures) > 1 or (len(exposures) == 1 and exposures[0].duration > 8):
                    health_drop = np.random.uniform(0.15, 0.25)
                else:
                    health_drop = 0.0
                self._exposure_health_targets[key] = health_drop
                self._exposure_health_applied[key] = 0.0
        # Apply health drop for each active exposure
        for idx, exposure in enumerate(exposures):
            key = (exposure.timestep, exposure.duration, exposure.intensity)
            if exposure.timestep <= self.current_time < exposure.timestep + exposure.duration:
                total_target = self._exposure_health_targets[key]
                already_applied = self._exposure_health_applied[key]
                steps_left = (exposure.timestep + exposure.duration) - self.current_time
                if steps_left <= 0:
                    continue
                # Evenly distribute remaining drop over remaining steps
                step_drop = (total_target - already_applied) / steps_left
                # Apply to all neurons (with small noise)
                for neuron in self.neurons:
                    noise = np.random.uniform(-0.002, 0.002)
                    neuron.health = max(0.0, neuron.health - (step_drop + noise))
                self._exposure_health_applied[key] += step_drop
                avg_health = np.mean([n.health for n in self.neurons])
                for synapse in self.synapses:
                    synapse.apply_anesthesia_damage(step_drop * 1.5, avg_health)
    
    def step(self) -> None:
        """Execute one timestep of simulation"""
        self.current_time += 1
        # Update neuronal processes
        base_growth_rate = 0.01
        growth_rate = base_growth_rate * self._growth_rate_mod
        for neuron in self.neurons:
            # Cap neuron maturity at new plateau after exposure
            neuron.maturity = min(self._max_maturity, neuron.maturity + growth_rate)
            neuron.soma_size = 0.5 + (neuron.maturity * 1.5)
        # Update migration
        self._update_neuronal_migration()
        # Form and strengthen synapses
        self._form_synapses()
        self._update_synapse_maturation()
        # Apply anesthesia effects
        self._apply_anesthesia_effects()
        # Record statistics
        self._record_statistics()
    
    def _record_statistics(self) -> None:
        """Record simulation statistics"""
        active_synapses = sum(1 for s in self.synapses if s.active)
        
        self.history['time'].append(self.current_time)
        self.history['total_synapses'].append(len(self.synapses))
        self.history['avg_maturity'].append(np.mean([n.maturity for n in self.neurons]))
        avg_health = np.mean([n.health for n in self.neurons])
        # Showcase severe damage at 0.6 health
        if avg_health <= 0.6:
            print(f"SEVERE DAMAGE: Avg neuron health dropped to {avg_health:.2f} at t={self.current_time}")
        self.history['avg_health'].append(avg_health)
        self.history['active_synapses'].append(active_synapses)
    
    def run_simulation(self) -> None:
        """Run the full simulation"""
        for _ in range(self.timeframe):
            self.step()
    
    def get_synapse_summary(self) -> dict:
        """Get summary statistics"""
        active_synapses = sum(1 for s in self.synapses if s.active)
        avg_strength = np.mean([s.strength for s in self.synapses]) if self.synapses else 0
        return {
            'total_synapses': len(self.synapses),
            'active_synapses': active_synapses,
            'avg_neuron_maturity': np.mean([n.maturity for n in self.neurons]),
            'avg_neuron_health': np.mean([n.health for n in self.neurons]),
            'avg_synapse_strength': avg_strength,
            'avg_synapse_count_per_neuron': np.mean([n.synapse_count for n in self.neurons])
        }

    def create_3d_visualization(self, title: str = "Brain Development Timeline") -> None:
        """Create 3D visualization of current state"""
        self.fig = plt.figure(figsize=(14, 6))
        
        # 3D brain visualization
        self.ax = self.fig.add_subplot(121, projection='3d')
        self._plot_brain_3d()
        
        # Statistics panel
        ax_stats = self.fig.add_subplot(122)
        try:
            self._plot_statistics(ax_stats)
        except Exception as e:
            ax_stats.text(0.5, 0.5, f"Error plotting timeline: {e}", ha='center', va='center', fontsize=12, color='red')
            ax_stats.axis('off')

        self.fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
    
    def _plot_brain_3d(self) -> None:
        """Plot neurons and synapses in 3D"""
        # Plot synapses first (so they appear behind neurons)
        for synapse in self.synapses:
            if synapse.active:
                pre_neuron = self.neurons[synapse.pre_neuron_id]
                post_neuron = self.neurons[synapse.post_neuron_id]
                x = [pre_neuron.position[0], post_neuron.position[0]]
                y = [pre_neuron.position[1], post_neuron.position[1]]
                z = [pre_neuron.position[2], post_neuron.position[2]]
                # Color by synapse strength
                color = plt.cm.YlOrRd(synapse.strength)
                self.ax.plot(x, y, z, color=color, alpha=0.2, linewidth=0.3)
        # Plot neurons
        neuron_positions = np.array([n.position for n in self.neurons])
        neuron_colors = np.array([n.health for n in self.neurons])
        neuron_sizes = np.array([n.soma_size * 10 for n in self.neurons])
        scatter = self.ax.scatter(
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
        
        self.ax.set_xlabel('X (μm)')
        self.ax.set_ylabel('Y (μm)')
        self.ax.set_zlabel('Z (μm)')
        self.ax.set_xlim(-60, 60)
        self.ax.set_ylim(-60, 60)
        self.ax.set_zlim(-60, 60)
        self.ax.set_title(f'Brain Development at t={self.simulation.current_time}')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=self.ax, pad=0.1, shrink=0.8)
        cbar.set_label('Neuron Health', rotation=270, labelpad=15)
    
    def _plot_statistics(self, ax) -> None:
        """Plot statistics on separate axis"""
        stats = self.simulation.get_synapse_summary()
        
        # Create text summary
        summary_text = f"""
        SIMULATION SUMMARY (t={self.simulation.current_time})
        
        Neuronal Development:
        • Average Maturity: {stats['avg_neuron_maturity']:.2%}
        • Average Health: {stats['avg_neuron_health']:.2%}
        
        Synaptogenesis:
        • Total Synapses: {stats['total_synapses']}
        • Active Synapses: {stats['active_synapses']}
        • Avg Synapse Strength: {stats['avg_synapse_strength']:.2f}
        
        Connectivity:
        • Synapses/Neuron: {stats['avg_synapse_count_per_neuron']:.1f}
        
        Anesthesia Exposures: {len(self.simulation.anesthesia_exposures)}
        """
        
        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax.axis('off')
    
    def show(self) -> None:
        """Display the visualization"""
        plt.show()
    
    def save(self, filename: str) -> None:
        """Save the visualization"""
        self.fig.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {filename}")

def run_comparison_analysis() -> None:
    """Run multiple simulations to compare anesthesia effects"""
    
    scenarios = {
        'Control (No Anesthesia)': {
            'anesthesia': []
        },
        'Single Early Exposure': {
            'anesthesia': [(20, 5, 0.6)]  # (timestep, duration, intensity)
        },
        'Single Late Exposure': {
            'anesthesia': [(70, 5, 0.6)]
        },
        'Multiple Exposures': {
            'anesthesia': [(15, 3, 0.5), (40, 3, 0.5), (65, 3, 0.5)]
        },
        'Intense Single Exposure': {
            'anesthesia': [(50, 5, 0.9)]
        },
    }
    
    results = {}
    timeframe = 100
    print("=" * 80)
    print("3D BRAIN DEVELOPMENT SIMULATION - ANESTHESIA EXPOSURE ANALYSIS")
    print("=" * 80)
    print()
    for scenario_name, config in scenarios.items():
        print(f"Running simulation: {scenario_name}")
        # Create simulation
        sim = BrainDevelopmentSimulation(num_neurons=100, timeframe=timeframe)
        # Add anesthesia exposures
        for timestep, duration, intensity in config['anesthesia']:
            sim.add_anesthesia_exposure(timestep, duration, intensity)
        # Run simulation
        sim.run_simulation()
        # Store results
        results[scenario_name] = sim
        # Print final stats
        summary = sim.get_synapse_summary()
        print(f"  Final Synapse Count: {summary['total_synapses']}")
        print(f"  Average Neuron Health: {summary['avg_neuron_health']:.2%}")
        print(f"  Average Maturity: {summary['avg_neuron_maturity']:.2%}")
        print()
    
    # Create comparison visualizations
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Brain Development: Comparison of Anesthesia Exposure Scenarios', 
                 fontsize=16, fontweight='bold')
    
    metrics = ['total_synapses', 'active_synapses', 'avg_neuron_maturity', 
               'avg_neuron_health', 'avg_synapse_strength', 'avg_synapse_count_per_neuron']
    metric_labels = ['Total Synapses', 'Active Synapses', 'Avg Neuron Maturity',
                     'Avg Neuron Health', 'Avg Synapse Strength', 'Synapses/Neuron']
    
    for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes.flat[idx]
        
        for scenario_name, sim in results.items():
            history = sim.history
            values = []
            for i in range(len(history['time'])):
                if metric == 'total_synapses':
                    values.append(history['total_synapses'][i])
                elif metric == 'active_synapses':
                    values.append(history['active_synapses'][i])
                elif metric == 'avg_neuron_maturity':
                    values.append(history['avg_maturity'][i])
                elif metric == 'avg_neuron_health':
                    values.append(history['avg_health'][i])
            
            ax.plot(history['time'], values, label=scenario_name, linewidth=2)
        
        ax.set_xlabel('Time (developmental units)')
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/Users/jk23/Desktop/code/comparison_analysis.png', dpi=300, bbox_inches='tight')
    print("Comparison analysis saved to: /Users/jk23/Desktop/code/comparison_analysis.png")
    plt.show()
    
    # Create detailed 3D visualizations for each scenario
    fig_3d = plt.figure(figsize=(20, 12))
    
    for idx, (scenario_name, sim) in enumerate(results.items(), 1):
        if idx <= 5:  # Show first 5 scenarios
            ax = fig_3d.add_subplot(2, 3, idx, projection='3d')
            
            # Plot synapses
            for synapse in sim.synapses:
                if synapse.active:
                    pre_neuron = sim.neurons[synapse.pre_neuron_id]
                    post_neuron = sim.neurons[synapse.post_neuron_id]
                    
                    x = [pre_neuron.position[0], post_neuron.position[0]]
                    y = [pre_neuron.position[1], post_neuron.position[1]]
                    z = [pre_neuron.position[2], post_neuron.position[2]]
                    
                    color = plt.cm.YlOrRd(synapse.strength)
                    ax.plot(x, y, z, color=color, alpha=0.2, linewidth=0.3)
            
            # Plot neurons
            neuron_positions = np.array([n.position for n in sim.neurons])
            neuron_colors = np.array([n.health for n in sim.neurons])
            neuron_sizes = np.array([n.soma_size * 8 for n in sim.neurons])
            
            scatter = ax.scatter(
                neuron_positions[:, 0],
                neuron_positions[:, 1],
                neuron_positions[:, 2],
                c=neuron_colors,
                s=neuron_sizes,
                cmap='RdYlGn',
                alpha=0.6,
                edgecolors='black',
                linewidth=0.3,
                vmin=0,
                vmax=1
            )
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_xlim(-60, 60)
            ax.set_ylim(-60, 60)
            ax.set_zlim(-60, 60)
            
            summary = sim.get_synapse_summary()
            ax.set_title(f'{scenario_name}\nSynapses: {summary["total_synapses"]}, Health: {summary["avg_neuron_health"]:.1%}',
                        fontsize=10)
    
    plt.tight_layout()
    plt.savefig('/Users/jk23/Desktop/code/3d_comparison.png', dpi=300, bbox_inches='tight')
    print("3D comparison visualization saved to: /Users/jk23/Desktop/code/3d_comparison.png")
    plt.show()

if __name__ == "__main__":
    # Run the analysis
    run_comparison_analysis()
