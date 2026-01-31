import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import TwoLocal
from qiskit.quantum_info import Statevector
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
import warnings
warnings.filterwarnings('ignore')

print("╔════════════════════════════════════════════════════════╗")
print("║   QUANTUM DISSOCIATION CURVE GENERATOR                 ║")
print("╚════════════════════════════════════════════════════════╝\n")

# --- SETTINGS ---
# We will scan distances from 0.5 to 2.5 Angstroms
distances = [0.5, 0.735, 1.0, 1.5, 2.0, 2.5]
energies = []
exact_energies = []

print(f"🔬 Simulating H2 at {len(distances)} different molecular distances...")

def get_qubit_op(dist):
    # Dynamic Driver: Changes atom position based on 'dist'
    driver = PySCFDriver(atom=f"H 0 0 0; H 0 0 {dist}", basis='sto-3g')
    problem = driver.run()
    mapper = JordanWignerMapper()
    op = mapper.map(problem.hamiltonian.second_q_op())
    return op, problem.nuclear_repulsion_energy

def solve_vqe(operator):
    # The same reliable "TwoLocal" circuit you used before
    ansatz = TwoLocal(num_qubits=4, rotation_blocks='ry', entanglement_blocks='cz', reps=1)
    
    def calculate_energy(params):
        bound_qc = ansatz.assign_parameters(params)
        init_qc = QuantumCircuit(4)
        init_qc.x(0); init_qc.x(1) # Hartree-Fock Init
        full_qc = init_qc.compose(bound_qc)
        psi = Statevector.from_instruction(full_qc)
        return psi.expectation_value(operator).real

    # Optimize
    init_params = np.random.random(ansatz.num_parameters) * 0.01
    res = minimize(calculate_energy, init_params, method='COBYLA', tol=1e-4)
    return res.fun

# --- THE SCIENTIFIC LOOP ---
for i, d in enumerate(distances):
    print(f"\n[Step {i+1}/{len(distances)}] Distance: {d} Å")
    
    # 1. Get Physics
    qubit_op, nuc_rep = get_qubit_op(d)
    
    # 2. Run Quantum Simulation
    vqe_result = solve_vqe(qubit_op)
    total_energy = vqe_result + nuc_rep
    energies.append(total_energy)
    
    print(f"   -> Total Energy: {total_energy:.4f} Ha")

# --- PLOTTING ---
print("\n" + "="*60)
print("📊 GENERATING PLOT...")
print("="*60)

# Create a simple ASCII graph for the terminal
min_energy = min(energies)
min_index = energies.index(min_energy)
optimal_dist = distances[min_index]

print(f"\n✅ OPTIMAL BOND LENGTH FOUND: {optimal_dist} Angstroms")
print(f"✅ MINIMUM ENERGY STATE:    {min_energy:.4f} Hartree")

# Simple visualization
plt.figure(figsize=(10, 6))
plt.plot(distances, energies, 'o-', label="VQE Simulation (Quantum)")
plt.xlabel("Interatomic Distance (Angstrom)")
plt.ylabel("Energy (Hartree)")
plt.title("H2 Dissociation Curve (Quantum Simulation)")
plt.grid(True)
plt.axvline(x=0.735, color='r', linestyle='--', label="Theoretical Bond Length")
plt.legend()
plt.savefig("quantum_bond_curve.png")
print("\n🖼️  Graph saved to 'quantum_bond_curve.png'")
print("   (Use Windows Explorer to open \\\\wsl$\\Ubuntu\\root\\Documents\\quantum_bond_curve.png)")