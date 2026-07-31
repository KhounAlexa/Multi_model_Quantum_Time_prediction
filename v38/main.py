
import random

from pathlib import Path
from qiskit import QuantumCircuit
import random
import pandas as pd
from qiskit import qasm3
import pickle
from pathlib import Path

from circuit_to_dag import  clean_circuit, circ_to_dag_with_data

from simulation import calculate_average_execution_time,calculate_execution_time
from circuit_to_dag import circ_to_dag_with_data
# from train import training
from simulation import calculate_average_execution_time, calculate_execution_time
from qiskit import QuantumCircuit
import random
import pandas as pd
from qiskit import qasm3
import pickle
from pathlib import Path
import torch
from qiskit_aer import AerSimulator
from data_generation import random_circuit_unified,_save_circuit_qasm_named
from circuit_to_dag import load_qasm_any, clean_circuit, circ_to_dag_with_data
from feature_extraction import create_feature_dict, refine_training_data, standardization_training_data,extract_features 
from simulation import calculate_average_execution_time,calculate_execution_time
from circuit_to_dag import circ_to_dag_with_data




def generate_dataset(output_dir: Path, n_circuits: int, qubit_range=(2, 25), depth_range=(5, 500)):
    """Step 1: generate circuits, save to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files = []
    for i in range(n_circuits):
        nq = random.randint(*qubit_range)
        d = random.randint(*depth_range)
        qc = random_circuit_unified(nq, d)
        fname = _save_circuit_qasm_named(qc, output_dir, i)
        saved_files.append(fname)
    return saved_files

def time_circuit(circuits_folder,source_path):

    # 3 passes, each into its own folder
    for i in range(1, 4):
        calculate_execution_time(circuits_folder, f"{source_path}/statevector_{i}", max_qubits=25)

    # average across the 3 passes
    calculate_average_execution_time(source_path, 3, "statevector")




def generate_training_sample_execution_time(data):
    training_data, scores_list = [], []
    for items in data.itertuples():
        circ = items[1]
        time_taken = items[2]
        qc = qasm3.loads(circ)
        qc = clean_circuit(qc)
        global_features = create_feature_dict(qc)
        circ_graph_feature = circ_to_dag_with_data(qc, list(global_features.values()), n_qubit=25)
        training_data.append(circ_graph_feature)
        scores_list.append(time_taken)
    return (training_data, scores_list)




if __name__ == "__main__":

    # This is for external Test
    # output_dir = Path("v38/circuits_for_test")
    # source_path = Path("v38/circuits_for_test_simulated_file")

    # This is for test that differ from external
    # output_dir = Path("v38/circuit_for_test_differ_from_external")
    # source_path = Path("v38/circuit_for_test_differ_from_external_simulated_file")

    # This is for test QAOA
    output_dir = Path("v38/circuit_for_test_qaoa_p1-12_n2-25")
    source_path = Path("v38/circuit_for_test_qaoa_p1-12_n2-25_simulated_file")

    n_circuits = 1000
    qubit_range= (2,25)
    depth_range=(5,500)
    # print(f"Generating {n_circuits} circuits...")
    # generate_dataset(output_dir,n_circuits,qubit_range,depth_range)
    # print(f"Generating {n_circuits} Completed")
    

  
    print("Timing Data and Calculate AVG")
    time_circuit(output_dir,source_path)
    print("Timing Data and Calculate AVG Completed")

    # data = pd.read_csv(f"{source_path}/dataset_with_zones.csv")
    # sample, time_taken = generate_training_sample_execution_time(data)
    # print(sample)  
    # print("*"*90)  
    # sample_1 = refine_training_data(sample)
    # print ("sample 1 : ",sample_1)
    # print("*"*90)  
    # sample_2 = standardization_training_data(sample_1)
    # for i in range(len(sample_2)):
    #     sample_2[i].y = time_taken[i]
    # print ("sample 2 : ",sample_2)




    # for items in data.itertuples():
    #     circ = items[1]
    #     qx = qasm3.loads(circ)
    #     qx = clean_circuit(qx)

    # print(extract_features(qx))
    # print("*" * 50)

    # feature_dict = create_feature_dict(qx)
    # print(feature_dict)
    # for i, key in enumerate(feature_dict.keys()):
    #     print(f"{i:2d}: {key}")


    
