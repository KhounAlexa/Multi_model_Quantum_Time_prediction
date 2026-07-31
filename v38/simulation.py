from pathlib import Path
from multiprocessing import Process, Queue
import pandas as pd
from qiskit import qasm3
from qiskit_aer import AerSimulator
from validate_circuit import clean_circuit, load_qasm_any


_SIM_TIMEOUT = 300  # seconds — a hung circuit is skipped instead of freezing the whole run


def _sim_worker(circ, max_qubits, result_q):
    try:
        if max_qubits and circ.num_qubits > max_qubits:
            result_q.put(None)
            return

        qc = clean_circuit(circ)

        simulator = AerSimulator(method='statevector')
        result = simulator.run(qc, shots=1).result()

        result_q.put(result.time_taken)
    except Exception:
        result_q.put(None)


def get_statevector_time(circ, max_qubits=None):
    q = Queue()
    p = Process(target=_sim_worker, args=(circ, max_qubits, q), daemon=True)
    p.start()
    p.join(_SIM_TIMEOUT)

    if p.is_alive():
        p.terminate()
        p.join()
        return None  # hung past the timeout -> give up on this one circuit, keep going

    return q.get_nowait() if not q.empty() else None


def calculate_execution_time(circuits_folder, output_folder, max_qubits=None):
    circuits_folder = Path(circuits_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    qasm_files = sorted(f for f in circuits_folder.iterdir() if f.suffix == ".qasm")
    total = len(qasm_files)

    already_done = sum(1 for f in qasm_files if (output_folder / (f.stem + ".csv")).exists())
    print(f"[{output_folder.name}] {already_done}/{total} already done, {total - already_done} left")

    done = already_done
    for file in qasm_files:
        out_csv = output_folder / (file.stem + ".csv")
        if out_csv.exists():
            continue  # resume-safe: skip circuits already timed in this pass

        qc = load_qasm_any(str(file))
        time_taken = get_statevector_time(qc, max_qubits)
        num_qubit = qc.num_qubits
        num_depth = qc.depth()
        print("num qubit : ",num_qubit)
        print("num depth: ",num_depth)


        done += 1
        if time_taken is None:
            print(f"[{output_folder.name}] [{done}/{total}] {file.name} -> SKIPPED (too many qubits)")
            continue

        data = pd.DataFrame({
            'quantum_circuit': [file.read_text()],
            'num_depth' : [num_depth],
            'num_qubits': [num_qubit],
            'time_taken': [time_taken]
        })
        data.to_csv(out_csv, index=False)
        print(f"[{output_folder.name}] [{done}/{total}] {file.name} -> {time_taken:.4f}s")



def calculate_average_execution_time(source_path, num,label):
    
    folder_1 = Path(source_path) / (label + '_1')
    final_result = pd.DataFrame(columns=["quantum_circuit", "time_taken", "device"])
    for filename in folder_1.iterdir():
        if filename.suffix != ".csv":
            continue
        filename = filename.name
        data = pd.read_csv(Path(source_path) / (label + '_1') / filename)
        quantum_circuit = data['quantum_circuit']
        num_depth = data['num_depth']
        num_qubits = data['num_qubits']
        time_taken = data['time_taken']
        for i in range(2, num + 1):
            data = pd.read_csv(Path(source_path) / (label + '_' + str(i)) / filename)
            time_taken += data['time_taken']
        time_taken /= num
        final_result = pd.concat([
            final_result,
            pd.DataFrame({'quantum_circuit': quantum_circuit,'num_depth':num_depth, 'num_qubits': num_qubits, 'time_taken': time_taken, 'device': label})
        ], ignore_index=True)
    final_result.to_csv(Path(source_path) / (label + '.csv'), index=False)
    return "calculated average execution time for " + label + " and saved to " + str(Path(source_path) / (label + '.csv'))