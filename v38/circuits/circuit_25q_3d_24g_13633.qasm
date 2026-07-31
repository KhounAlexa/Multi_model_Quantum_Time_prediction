OPENQASM 3.0;
include "stdgates.inc";
gate rxx(p0) _gate_q_0, _gate_q_1 {
  h _gate_q_0;
  h _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  h _gate_q_1;
  h _gate_q_0;
}
gate rzz(p0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
qubit[25] q;
cx q[24], q[19];
tdg q[22];
p(1.23894013370198) q[16];
ccx q[10], q[4], q[17];
rx(0.7080053930722877) q[3];
rxx(5.628682607156338) q[13], q[11];
s q[2];
rzz(2.255949775111696) q[8], q[23];
h q[6];
sdg q[20];
p(4.599138574509028) q[11];
t q[10];
cry(1.085244097184448) q[9], q[1];
p(1.537005584365207) q[24];
p(0.8759918965709088) q[24];
rz(5.099102050840652) q[14];
x q[16];
tdg q[11];
h q[0];
t q[5];
s q[1];
s q[9];
h q[3];
sx q[14];
