from pathlib import Path
from circuit_to_dag import load_qasm_any

def check_folder(output_folder):
    output_folder = Path(output_folder)
    sizes, depths, qubits = [], [], []

    for f in output_folder.glob("*.qasm"):
        qc = load_qasm_any(str(f))
        sizes.append(qc.size())
        depths.append(qc.depth())
        qubits.append(qc.num_qubits)

    print(f"{len(sizes)} circuits checked")
    print(f"size:   min={min(sizes)}  max={max(sizes)}  avg={sum(sizes)/len(sizes):.0f}")
    print(f"depth:  min={min(depths)}  max={max(depths)}  avg={sum(depths)/len(depths):.0f}")
    print(f"qubits: min={min(qubits)}  max={max(qubits)}")

    # flag anything way bigger than the rest
    avg_size = sum(sizes) / len(sizes)
    big = [(f.name, s) for f, s in zip(output_folder.glob("*.qasm"), sizes) if s > avg_size * 5]
    if big:
        print(f"\n{len(big)} circuits are 5x+ bigger than average -- worth a look:")
        for name, s in big:
            print(f"  {name}: size={s}")