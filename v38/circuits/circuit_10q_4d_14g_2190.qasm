OPENQASM 3.0;
include "stdgates.inc";
gate rzz(p0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
gate rxx(p0) _gate_q_0, _gate_q_1 {
  h _gate_q_0;
  h _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  h _gate_q_1;
  h _gate_q_0;
}
qubit[10] q;
cy q[5], q[9];
t q[4];
cp(0.7340023331556969) q[8], q[1];
rzz(2.821620835022418) q[5], q[1];
h q[9];
ry(2.62318581335128) q[2];
cx q[4], q[1];
rx(5.871118640126786) q[7];
s q[2];
rx(5.699262147220435) q[4];
rxx(3.1607066035332436) q[3], q[6];
rz(4.503131971232414) q[9];
cswap q[8], q[3], q[7];
rz(6.1388844278368575) q[2];
